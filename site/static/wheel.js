// The README uses the same SVG without the controls.
document.addEventListener('DOMContentLoaded', () => {
  const root = document.getElementById('solver-explorer');
  if (!root) return;
  const find = selector => root.querySelector(selector);
  const choice = key => find(`[data-choice="${key}"] text`);
  const examples = [
    { name: 'DDP', preset: 'Ddp', choices: 'exact rollout line merit al',
      text: 'DDP uses second derivatives of the dynamics. Riccati recursion computes feedback gains for the nonlinear rollout.' },
    { name: 'iLQR', preset: 'Ddp', choices: 'gn rollout line merit al',
      text: 'Only the curvature model changes from DDP. Gauss–Newton omits second derivatives of the dynamics.' },
    { name: 'Filter SQP', preset: 'FilterSqp', choices: 'exact linear trust filter direct',
      text: 'A filter compares cost and constraint violation when deciding whether to accept the QP step.' },
    { name: 'Funnel SQP', preset: 'FunnelSqp', choices: 'exact linear trust funnel direct',
      text: 'Only the acceptance test changes from Filter SQP. A funnel sets an upper limit on constraint violation.' },
    { name: 'Interior point', preset: 'InteriorPoint', choices: 'exact linear line filter barrier',
      text: 'A barrier handles inequalities. A filter judges trial steps during the line search.' },
    { name: 'Proximal AL', preset: 'ProximalAl', choices: 'exact linear line merit al',
      text: 'An augmented Lagrangian handles constraints. A line search chooses the step length.' },
    { name: 'Levenberg–Marquardt', preset: 'LevenbergMarquardt', choices: 'gn linear damping merit al',
      text: 'Levenberg–Marquardt damps the Gauss–Newton step. An augmented Lagrangian handles constraints.' }
  ];

  const size = find('#size');
  const backend = find('#backend');
  const layout = find('#layout');
  const filter = examples.find(e => e.preset === 'FilterSqp');
  let current = filter;
  let staged = true;
  let intervals = 80;
  let variables = 3 * intervals + 2;
  let previous;
  const overrides = {qp: '', linear: ''};
  const names = {Daqp: 'DAQP', Piqp: 'PIQP', Interior: 'Interior point',
                 Riccati: 'Riccati', Dense: 'Dense LDLᵀ', Mumps: 'Sparse LDLᵀ'};
  const costs = {
    ls: 'Least squares measures the sum of squared residuals. The step updates the variables used to compute them.',
    f: 'A scalar cost returns one number. Its Hessian contributes to the step when supplied.',
    both: 'The scalar cost and squared residuals share the same variables.'
  };

  function updateSize(ocp) {
    if (!size.checkValidity()) size.value = staged ? intervals : variables;
    if (staged !== ocp) {
      size.max = ocp ? 1000000 : 3000002;
      size.value = ocp ? intervals : variables;
      staged = ocp;
    }
    if (ocp) intervals = size.valueAsNumber;
    variables = ocp ? 3 * intervals + 2 : size.valueAsNumber;
    find('#unit').textContent = ocp ? 'Time intervals' : 'Variables';
    const dimensions = ocp
        ? `Pendulum: angle and speed at ${intervals + 1} knots, plus ${intervals} torques (${variables} variables).`
        : `One step updates a vector of ${variables} variables.`;
    find('#dimensions').textContent = dimensions + ' ' + costs[find('#cost').value];

    return variables;
  }

  // Match ResolveAuto in check_config.cc and UsesDenseQp in qp_step.cc.
  function updateSolver(n, ocp, dense, sqp, ddp, preset) {
    const limit = dense ? 300 : 100;
    const small = n <= limit;
    const denseLdl = dense || n <= 50;
    const family = sqp ? 'qp' : 'linear';
    const auto = sqp ? (small ? 'Daqp' : ocp ? 'Interior' : 'Piqp')
                     : (ocp ? 'Riccati' : denseLdl ? 'Dense' : 'Mumps');
    const allowed = sqp ? ['Daqp', 'Piqp', 'Interior']
                        : ddp ? [] : ['Dense', 'Mumps'];
    const override = ddp ? '' : overrides[family];
    const active = override || auto;
    const inner = ocp ? 'Riccati' : small ? 'Dense LDLᵀ' : 'Sparse LDLᵀ';
    const label = key => key === 'Interior' ? 'Interior point → ' + inner : names[key];
    find('#solver-label').textContent = sqp ? 'QP solver' : 'Linear solver';
    backend.replaceChildren(new Option(ddp ? 'Riccati (required)' : 'Auto · ' + names[auto], ''));
    for (const key of allowed) backend.add(new Option(names[key], key));
    backend.value = override;
    backend.disabled = ddp;
    backend.onchange = () => {
      overrides[family] = backend.value;
      show(current);
    };

    let rule;
    if (sqp) {
      rule = `Auto uses DAQP up to ${limit} variables, then ${ocp ? 'interior point with Riccati' : 'PIQP'}. All three QP solvers remain available.`;
    } else if (ddp) {
      rule = 'The rollout needs feedback gains from Riccati. The solver is fixed.';
    } else if (ocp) {
      rule = 'Auto uses Riccati for the stages. Either LDLᵀ solver can factor the full system.';
    } else if (dense) {
      rule = 'Auto uses dense LDLᵀ at every size. You can also select sparse LDLᵀ.';
    } else {
      rule = 'Auto uses dense LDLᵀ through 50 variables, then sparse LDLᵀ.';
      if (preset === 'LevenbergMarquardt' && !denseLdl) {
        rule += ' This example assumes at most 60% can be eliminated independently. Above 60%, Auto uses Schur.';
      }
    }
    find('#note').textContent = rule;
    return {auto, active, override, solverName: label(active)};
  }

  function show(example) {
    const ocp = layout.value === 'ocp';
    const dense = layout.value === 'dense';
    const n = updateSize(ocp);
    for (const e of examples) e.button.disabled = e.preset === 'Ddp' && !ocp;
    const fallback = example.button.disabled;
    current = fallback ? filter : example;
    for (const e of examples) e.button.setAttribute('aria-pressed', e === current);
    const {name, preset, choices, text} = current;
    const sqp = preset.endsWith('Sqp');
    const ddp = preset === 'Ddp';
    const {auto, active, override, solverName} = updateSolver(n, ocp, dense, sqp, ddp, preset);

    const solver = active === 'Riccati' ? 'riccati' : sqp ? 'qp' : 'ldl';
    const selected = new Set(choices.split(' '));
    selected.add(solver);
    find('#qp-name').textContent = sqp ? names[active] : 'QP solver';
    choice('ldl').textContent = solver === 'ldl' ? names[active] : 'LDLᵀ';
    for (const option of root.querySelectorAll('[data-choice]')) {
      const key = option.dataset.choice;
      option.classList.toggle('chosen', selected.has(key));
      option.classList.toggle('unavailable', (!ocp && ['riccati', 'rollout'].includes(key)) ||
                            (layout.value === 'sparse' && key === 'bfgs'));
      option.classList.toggle('override', !!override && key === 'ldl' && !sqp);
    }
    find('#qp-inner').classList.toggle('override', !!override && sqp);
    const short = preset === 'LevenbergMarquardt' ? 'LM' : name;
    find('#wheel-name').textContent = short;
    find('#wheel-name').setAttribute('font-size', short.length > 10 ? 20 : 27);
    const route = name + (sqp ? ' → QP → ' : ' → ') + solverName;
    find('#route').textContent = route + (override ? ' (override)' : ddp ? '' : ' (default)');
    const settings = Array.from(root.querySelectorAll('.chosen text'), el => el.textContent);
    find('#wheel-title').textContent = [route, ...settings].join(', ');

    const availability = ocp ? 'All seven examples are available.'
        : 'DDP and iLQR need stages.' + (dense ? '' : ' Full BFGS needs a dense or staged layout.');
    let change = '';
    if (fallback) change = 'Switched to Filter SQP. ';
    else if (previous && previous.preset === preset) {
      if (previous.auto !== auto) {
        change = `Default changed from ${names[previous.auto]} to ${names[auto]}. `;
      } else if (previous.cost !== find('#cost').value) {
        change = 'Same solver choices and default. ';
      }
    }
    previous = {preset, auto, cost: find('#cost').value};
    find('#availability').textContent = change + availability;

    const code = [`auto c = slop::presets::${preset}();`];
    if (name === 'iLQR') code.push('c.curvature = slop::GaussNewton{};');
    if (override) code.push(sqp
        ? `c.subproblem = slop::QpSolver{.backend = slop::QpBackendType::k${active}};`
        : `c.subproblem = slop::Ldl{.backend = slop::LdlBackend::k${active}};`);
    find('pre').textContent = code.join('\n');
    find('#description').textContent = text;
  }

  for (const e of examples) {
    e.button = document.createElement('button');
    e.button.type = 'button';
    e.button.textContent = e.name;
    e.button.addEventListener('click', () => show(e));
    find('.algorithms').append(e.button);
  }
  size.addEventListener('input', () => {
    if (size.checkValidity()) show(current);
  });
  size.addEventListener('change', () => {
    if (!size.checkValidity()) show(current);
  });
  for (const control of root.querySelectorAll('.model select')) {
    control.addEventListener('change', () => show(current));
  }
  show(current);
  for (const el of root.querySelectorAll('[hidden]')) el.hidden = false;
});
