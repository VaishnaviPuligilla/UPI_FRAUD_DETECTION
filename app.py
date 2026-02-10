from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import time
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
import os
import uuid
import random
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'upi-fraud-detection-key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///upi_fraud.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# ---------- Email config ----------
SMTP_SERVER = 'smtp.gmail.com'
SMTP_PORT = 587
SENDER_EMAIL = os.getenv('SENDER_EMAIL')
SENDER_PASSWORD = os.getenv('SENDER_PASSWORD')

# ---------- Load trained models ----------
MODELS_DIR = 'saved_models'
model = joblib.load(os.path.join(MODELS_DIR, 'xgb_model.pkl'))
scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
label_encoder = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
feature_names = joblib.load(os.path.join(MODELS_DIR, 'feature_names.pkl'))
model_metrics = joblib.load(os.path.join(MODELS_DIR, 'metrics.pkl'))

# Type mapping: {'CASH_IN': 0, 'CASH_OUT': 1, 'DEBIT': 2, 'PAYMENT': 3, 'TRANSFER': 4}
TYPE_RISK = {0: 0.1, 1: 0.8, 2: 1.0, 3: 0.3, 4: 0.2}

# Track active simulations
active_simulations = {}


# ==================== Database Models ====================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Simulation(db.Model):
    id = db.Column(db.String(36), primary_key=True)
    user_email = db.Column(db.String(120), db.ForeignKey('user.email'), nullable=False)
    status = db.Column(db.String(20), default='running')
    total = db.Column(db.Integer, default=0)
    fraud_count = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Transaction(db.Model):
    id = db.Column(db.String(36), primary_key=True)
    simulation_id = db.Column(db.String(36), db.ForeignKey('simulation.id'), nullable=False)
    user_email = db.Column(db.String(120), db.ForeignKey('user.email'), nullable=False)
    transaction_type = db.Column(db.String(20), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    oldbalance_org = db.Column(db.Float, nullable=False)
    newbalance_org = db.Column(db.Float, nullable=False)
    oldbalance_dest = db.Column(db.Float, nullable=False)
    newbalance_dest = db.Column(db.Float, nullable=False)
    is_fraud = db.Column(db.Boolean, nullable=False)
    fraud_probability = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ==================== Transaction Generation ====================

def _make_legitimate():
    """Generate a transaction the model will classify as legitimate."""
    ttype = random.choice(['PAYMENT', 'CASH_IN', 'DEBIT'])
    amount = round(random.uniform(50, 5000), 2)
    old_org = round(random.uniform(10000, 80000), 2)
    new_org = round(old_org - amount, 2)
    old_dest = round(random.uniform(5000, 100000), 2)
    new_dest = round(old_dest + amount, 2)
    return {
        'type': ttype,
        'amount': amount,
        'oldbalanceOrg': old_org,
        'newbalanceOrig': new_org,
        'oldbalanceDest': old_dest,
        'newbalanceDest': new_dest,
    }


def _make_fraudulent():
    """Generate a transaction matching real fraud patterns from training data.
    Key patterns: amount == oldbalanceOrg (drains full balance),
    newbalanceOrig = 0 (account emptied), newbalanceDest = 0 (money vanishes)."""
    ttype = random.choice(['TRANSFER', 'CASH_OUT'])
    amount = round(random.choice([
        random.uniform(100, 5000),
        random.uniform(5000, 50000),
        random.uniform(50000, 500000),
        random.uniform(500000, 5000000),
    ]), 2)
    old_org = amount  # exact match: entire balance drained
    new_org = 0.0     # account emptied
    if ttype == 'TRANSFER':
        old_dest = 0.0
        new_dest = 0.0  # money vanishes
    else:  # CASH_OUT
        old_dest = round(random.uniform(0, 50000), 2)
        new_dest = 0.0  # destination doesn't reflect the gain
    return {
        'type': ttype,
        'amount': amount,
        'oldbalanceOrg': old_org,
        'newbalanceOrig': new_org,
        'oldbalanceDest': old_dest,
        'newbalanceDest': new_dest,
    }


def generate_five_transactions():
    """Return list of 5 transaction dicts with at least 1 model-confirmed fraud."""
    fraud_target = random.choice([1, 1, 2])

    # Build verified fraud transactions
    verified_fraud = []
    for _ in range(50):
        d = _make_fraudulent()
        is_f, prob = preprocess_and_predict(d)
        if is_f:
            verified_fraud.append(d)
            if len(verified_fraud) >= fraud_target:
                break

    # Build verified legit transactions
    legit_needed = 5 - len(verified_fraud)
    verified_legit = []
    for _ in range(50):
        d = _make_legitimate()
        is_f, prob = preprocess_and_predict(d)
        if not is_f:
            verified_legit.append(d)
            if len(verified_legit) >= legit_needed:
                break

    batch = verified_fraud + verified_legit
    # Pad if needed
    while len(batch) < 5:
        batch.append(_make_legitimate())
    batch = batch[:5]
    random.shuffle(batch)
    return batch


# ==================== Prediction ====================

def preprocess_and_predict(data):
    """Return (is_fraud: bool, probability: float)."""
    df = pd.DataFrame([data])
    df['type'] = label_encoder.transform(df['type'])
    df['balance_change_org'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['balance_change_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    df['empties_account'] = np.where(
        (df['newbalanceOrig'] == 0) & (df['oldbalanceOrg'] > 0), 1, 0)
    df['zero_dest_balance'] = np.where(df['oldbalanceDest'] == 0, 1, 0)
    df['amount_balance_ratio'] = df['amount'] / (df['oldbalanceOrg'] + 1)
    df['large_transaction'] = np.where(df['amount_balance_ratio'] > 0.9, 1, 0)
    df['type_risk_factor'] = df['type'].map(lambda x: TYPE_RISK.get(x, 0.5))
    df['balance_inconsistency'] = np.where(
        abs(df['balance_change_org'] - df['amount']) > 0.01, 1, 0)
    df['dest_gain_mismatch'] = np.where(
        df['balance_change_dest'] > df['amount'], 1, 0)
    df = df.replace([np.inf, -np.inf], 0).fillna(0)
    df = df[feature_names]
    scaled = scaler.transform(df)
    prob = float(model.predict_proba(scaled)[0][1])
    return prob > 0.5, prob


# ==================== Email ====================

def send_fraud_email(user_email, fraud_list):
    """Send one email listing all flagged transactions."""
    if not fraud_list:
        return
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = user_email
    msg['Subject'] = 'UPI Fraud Alert - Suspicious Transactions Detected'

    rows = ''
    for t in fraud_list:
        rows += (
            f"  Transaction ID : {t['id']}\n"
            f"  Type           : {t['type']}\n"
            f"  Amount         : Rs. {t['amount']:,.2f}\n"
            f"  Fraud Risk     : {t['probability']:.1%}\n"
            f"  Time           : {t['time']}\n"
            f"  {'_' * 40}\n\n"
        )

    body = (
        f"Fraud Detection Alert\n"
        f"{'=' * 50}\n\n"
        f"The automated UPI fraud detection system flagged\n"
        f"{len(fraud_list)} transaction(s) as potentially fraudulent.\n\n"
        f"{rows}"
        f"If you did not authorize these transactions,\n"
        f"contact your bank immediately.\n\n"
        f"-- UPI Fraud Detection System\n"
    )
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, user_email, msg.as_string())
        server.quit()
        print(f"[EMAIL] Sent fraud alert to {user_email}")
    except Exception as e:
        print(f"[EMAIL] Failed: {e}")


# ==================== Background Simulation ====================

def run_simulation(user_email, sim_id):
    with app.app_context():
        txn_data_list = generate_five_transactions()
        fraud_list = []

        for idx, txn_data in enumerate(txn_data_list):
            is_fraud, prob = preprocess_and_predict(txn_data)

            txn = Transaction(
                id=str(uuid.uuid4()),
                simulation_id=sim_id,
                user_email=user_email,
                transaction_type=txn_data['type'],
                amount=txn_data['amount'],
                oldbalance_org=txn_data['oldbalanceOrg'],
                newbalance_org=txn_data['newbalanceOrig'],
                oldbalance_dest=txn_data['oldbalanceDest'],
                newbalance_dest=txn_data['newbalanceDest'],
                is_fraud=is_fraud,
                fraud_probability=prob,
            )
            db.session.add(txn)

            sim = db.session.get(Simulation, sim_id)
            sim.total = idx + 1
            if is_fraud:
                sim.fraud_count += 1
                fraud_list.append({
                    'id': txn.id,
                    'type': txn.transaction_type,
                    'amount': txn.amount,
                    'probability': prob,
                    'time': txn.created_at.strftime('%Y-%m-%d %H:%M:%S'),
                })
            db.session.commit()

            print(f"[SIM {sim_id[:8]}] Txn {idx+1}/5  "
                  f"type={txn_data['type']}  amount={txn_data['amount']:.2f}  "
                  f"fraud={is_fraud}  prob={prob:.3f}")

            if idx < 4:
                time.sleep(60)

        sim = db.session.get(Simulation, sim_id)
        sim.status = 'completed'
        db.session.commit()

        if fraud_list:
            send_fraud_email(user_email, fraud_list)

        active_simulations.pop(sim_id, None)
        print(f"[SIM {sim_id[:8]}] Completed. Fraud: {len(fraud_list)}/5")


# ==================== Routes ====================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/simulate', methods=['POST'])
def simulate():
    email = request.form.get('email', '').strip()
    if not email:
        return redirect(url_for('index'))

    user = User.query.filter_by(email=email).first()
    if not user:
        user = User(email=email)
        db.session.add(user)
        db.session.commit()

    sim_id = str(uuid.uuid4())
    sim = Simulation(id=sim_id, user_email=email)
    db.session.add(sim)
    db.session.commit()

    t = threading.Thread(target=run_simulation, args=(email, sim_id), daemon=True)
    t.start()
    active_simulations[sim_id] = True

    return redirect(url_for('results', email=email, sim_id=sim_id))


@app.route('/results')
def results():
    email = request.args.get('email', '')
    sim_id = request.args.get('sim_id', '')
    if not email:
        return redirect(url_for('index'))

    current_sim = db.session.get(Simulation, sim_id) if sim_id else None
    current_txns = []
    if current_sim:
        current_txns = Transaction.query.filter_by(simulation_id=sim_id)\
            .order_by(Transaction.created_at.asc()).all()

    past_sims = Simulation.query.filter_by(user_email=email)\
        .filter(Simulation.id != sim_id)\
        .order_by(Simulation.created_at.desc()).limit(20).all()

    past_data = []
    for s in past_sims:
        txns = Transaction.query.filter_by(simulation_id=s.id)\
            .order_by(Transaction.created_at.asc()).all()
        past_data.append({'simulation': s, 'transactions': txns})

    return render_template('results.html',
                           email=email,
                           sim_id=sim_id,
                           current_sim=current_sim,
                           current_txns=current_txns,
                           past_data=past_data,
                           metrics=model_metrics)


@app.route('/api/simulation/<sim_id>')
def api_simulation(sim_id):
    sim = db.session.get(Simulation, sim_id)
    if not sim:
        return jsonify({'error': 'not found'}), 404

    txns = Transaction.query.filter_by(simulation_id=sim_id)\
        .order_by(Transaction.created_at.asc()).all()

    return jsonify({
        'status': sim.status,
        'total': sim.total,
        'fraud_count': sim.fraud_count,
        'transactions': [{
            'id': t.id,
            'type': t.transaction_type,
            'amount': t.amount,
            'oldbalance_org': t.oldbalance_org,
            'newbalance_org': t.newbalance_org,
            'oldbalance_dest': t.oldbalance_dest,
            'newbalance_dest': t.newbalance_dest,
            'is_fraud': t.is_fraud,
            'fraud_probability': t.fraud_probability,
            'timestamp': t.created_at.strftime('%Y-%m-%d %H:%M:%S'),
        } for t in txns],
    })


@app.route('/history/<email>')
def history(email):
    sims = Simulation.query.filter_by(user_email=email)\
        .order_by(Simulation.created_at.desc()).all()
    data = []
    for s in sims:
        txns = Transaction.query.filter_by(simulation_id=s.id)\
            .order_by(Transaction.created_at.asc()).all()
        data.append({'simulation': s, 'transactions': txns})
    return render_template('history.html', email=email, data=data)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, host='0.0.0.0', port=5000)