// Shared helper functions for building HTML from API data

function buildTransactionRows(transactions) {
  var html = '';
  for (var i = 0; i < transactions.length; i++) {
    var t = transactions[i];
    var bg = t.is_fraud ? '#fef2f2' : '#f0fdf4';
    var statusBadge = t.is_fraud
      ? '<span class="badge badge-fraud">FRAUD</span>'
      : '<span class="badge badge-safe">SAFE</span>';
    var col = t.is_fraud ? '#c0392b' : '#27ae60';
    var pct = (t.fraud_probability * 100).toFixed(1);
    var w = Math.round(t.fraud_probability * 100);
    html += '<tr style="background:' + bg + '">'
      + '<td>' + (i + 1) + '</td>'
      + '<td><span class="mono">' + t.id.substring(0, 12) + '</span></td>'
      + '<td><span class="badge badge-type">' + t.type + '</span></td>'
      + '<td style="font-weight:600">Rs. ' + t.amount.toFixed(2) + '</td>'
      + '<td>' + statusBadge + '</td>'
      + '<td><div class="risk-bar"><div class="risk-fill" style="width:' + w + 'px;background:' + col + '"></div>'
      + '<span class="risk-text" style="color:' + col + '">' + pct + '%</span></div></td>'
      + '<td class="text-muted">' + t.timestamp.split(' ')[1] + '</td>'
      + '</tr>';
  }
  return html;
}

function buildSimulationCard(sim) {
  var statusBadge = sim.status === 'completed'
    ? '<span class="badge badge-done">COMPLETED</span>'
    : '<span class="badge badge-running">RUNNING</span>';
  var fraudBadge = sim.fraud_count > 0
    ? '<span class="badge badge-fraud" style="margin-left:6px">' + sim.fraud_count + ' fraud</span>'
    : '';

  var rows = '';
  for (var i = 0; i < sim.transactions.length; i++) {
    var t = sim.transactions[i];
    var bg = t.is_fraud ? '#fef2f2' : 'transparent';
    var badge = t.is_fraud
      ? '<span class="badge badge-fraud">FRAUD</span>'
      : '<span class="badge badge-safe">SAFE</span>';
    var col = t.is_fraud ? '#c0392b' : '#27ae60';
    var pct = (t.fraud_probability * 100).toFixed(1);

    rows += '<tr style="background:' + bg + '">'
      + '<td>' + (i + 1) + '</td>'
      + '<td class="mono">' + t.id.substring(0, 12) + '</td>'
      + '<td><span class="badge badge-type">' + t.type + '</span></td>'
      + '<td style="font-weight:600">Rs. ' + t.amount.toFixed(2) + '</td>'
      + '<td>' + badge + '</td>'
      + '<td><span class="risk-text" style="color:' + col + '">' + pct + '%</span></td>'
      + '</tr>';
  }

  return '<div class="card">'
    + '<div class="card-header flex-between">'
    + '<span>' + sim.created_at + '</span>'
    + '<div>' + statusBadge + fraudBadge + '</div>'
    + '</div>'
    + '<div class="card-body"><div class="table-wrap"><table>'
    + '<thead><tr><th>#</th><th>ID</th><th>Type</th><th>Amount</th><th>Status</th><th>Risk</th></tr></thead>'
    + '<tbody>' + rows + '</tbody>'
    + '</table></div></div></div>';
}

function buildHistoryCard(sim) {
  var statusBadge = sim.status === 'completed'
    ? '<span class="badge badge-done">COMPLETED</span>'
    : '<span class="badge badge-running">RUNNING</span>';
  var fraudBadge = sim.fraud_count > 0
    ? '<span class="badge badge-fraud" style="margin-left:6px">' + sim.fraud_count + ' fraud</span>'
    : '';

  var rows = '';
  for (var i = 0; i < sim.transactions.length; i++) {
    var t = sim.transactions[i];
    var bg = t.is_fraud ? '#fef2f2' : 'transparent';
    var badge = t.is_fraud
      ? '<span class="badge badge-fraud">FRAUD</span>'
      : '<span class="badge badge-safe">SAFE</span>';
    var col = t.is_fraud ? '#c0392b' : '#27ae60';
    var pct = (t.fraud_probability * 100).toFixed(1);

    rows += '<tr style="background:' + bg + '">'
      + '<td>' + (i + 1) + '</td>'
      + '<td class="mono">' + t.id.substring(0, 12) + '</td>'
      + '<td><span class="badge badge-type">' + t.type + '</span></td>'
      + '<td style="font-weight:600">Rs. ' + t.amount.toFixed(2) + '</td>'
      + '<td><span class="text-muted">'
      + t.oldbalance_org.toFixed(2) + ' -> ' + t.newbalance_org.toFixed(2)
      + '</span></td>'
      + '<td><span class="text-muted">'
      + t.oldbalance_dest.toFixed(2) + ' -> ' + t.newbalance_dest.toFixed(2)
      + '</span></td>'
      + '<td>' + badge + '</td>'
      + '<td><span class="risk-text" style="color:' + col + '">' + pct + '%</span></td>'
      + '<td class="text-muted">' + t.timestamp.split(' ')[1] + '</td>'
      + '</tr>';
  }

  return '<div class="card">'
    + '<div class="card-header flex-between">'
    + '<span>' + sim.created_at + '</span>'
    + '<div>' + statusBadge
    + '<span style="margin-left:8px;font-size:12px;opacity:.7">' + sim.total + '/5 processed</span>'
    + fraudBadge + '</div>'
    + '</div>'
    + '<div class="card-body"><div class="table-wrap"><table>'
    + '<thead><tr><th>#</th><th>ID</th><th>Type</th><th>Amount</th>'
    + '<th>Balance (Org)</th><th>Balance (Dest)</th>'
    + '<th>Status</th><th>Risk</th><th>Time</th></tr></thead>'
    + '<tbody>' + rows + '</tbody>'
    + '</table></div></div></div>';
}
