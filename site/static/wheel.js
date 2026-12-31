// The README uses the same SVG without the controls.
document.addEventListener('DOMContentLoaded', () => {
  const root = document.getElementById('solver-explorer');
  if (!root) return;
  const find = selector => root.querySelector(selector);
  const choice = key => find(`[data-choice="${key}"] text`);
  const examples = [
    { name: 'DDP', preset: 'Ddp', choices: 'exact riccati rollout line merit al penalty',
      text: 'DDP uses second derivatives of the dynamics. Riccati recursion computes feedback gains for the nonlinear rollout.' },
    { name: 'iLQR', preset: 'Ddp', choices: 'gn riccati rollout line merit al penalty',
      text: 'Only the curvature model changes from DDP. Gauss–Newton omits second derivatives of the dynamics.' },
    { name: 'Filter SQP', preset: 'FilterSqp', choices: 'exact qp linear trust filter direct restore',
      text: 'A filter compares cost and constraint violation when deciding whether to accept the QP step.' },
    { name: 'Funnel SQP', preset: 'FunnelSqp', choices: 'exact qp linear trust funnel direct restore',
      text: 'Only the acceptance test changes from Filter SQP. A funnel sets an upper limit on constraint violation.' },
    { name: 'Interior point', preset: 'InteriorPoint', choices: 'exact auto linear line filter barrier restore',
      text: 'A barrier handles inequalities. A filter judges trial steps during the line search.' },
    { name: 'Proximal AL', preset: 'ProximalAl', choices: 'exact auto linear line merit al proximal',
      text: 'An augmented Lagrangian handles constraints. A line search chooses the step length.' },
    { name: 'Levenberg–Marquardt', preset: 'LevenbergMarquardt', choices: 'gn auto linear damping merit al penalty',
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
  let selected;
  let presetValues;
  let pending;
  let override = '';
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

  // The first six fields correspond to the wedges. The last one records
  // equality handling, dynamics and restoration, which are not on the wheel.
  const rows = wheelRows.trim().split('\n').map(line => {
    const [layouts, ...values] = line.split(' ');
    return {layouts: layouts.split(','), values};
  });
  const fields = ['curvature', 'subproblem', 'step', 'mechanism', 'acceptance', 'inequalities'];
  const types = {
    exact: 'ExactHessian', gn: 'GaussNewton', bfgs: 'QuasiNewton', lbfgs: 'LBfgs',
    zero: 'ZeroCurvature', riccati: 'Riccati', ldl: 'Ldl', cholesky: 'Cholesky',
    qp: 'QpSolver', lp: 'LpSolver', linear: 'LinearStep', rollout: 'NonlinearRollout',
    line: 'LineSearch', trust: 'TrustRegion', damping: 'LevenbergMarquardt',
    merit: 'MeritFunction', filter: 'Filter', funnel: 'Funnel',
    direct: 'Exact', barrier: 'Barrier', al: 'AugmentedLagrangian'
  };
  const modes = {
    exact: ['Exact', 'Exact', 'NoRelaxation'],
    restore: ['Exact', 'Exact', 'Restoration'],
    penalty: ['AugmentedLagrangian', 'Exact', 'NoRelaxation'],
    proximal: ['AugmentedLagrangian', 'AugmentedLagrangian', 'NoRelaxation']
  };
  const hidden = ['equalities', 'dynamics', 'relaxation'];
  const options = [...root.querySelectorAll('[data-choice]')];
  const labels = Object.fromEntries(options.map(el => [el.dataset.choice, el.querySelector('text').textContent]));
  labels.qp = 'QP';
  const modeNames = {
    Exact: 'exact', AugmentedLagrangian: 'augmented Lagrangian',
    NoRelaxation: 'none', Restoration: 'restoration'
  };
  const unavailable = {
    riccati: 'Riccati needs stages.',
    rollout: 'A nonlinear rollout needs a staged control problem.',
    bfgs: 'Full BFGS fills a sparse Hessian. Try L-BFGS.',
    cholesky: 'Ordinary Cholesky cannot handle the exact dynamics of a staged problem.'
  };

  const requirements = {
    rollout: 'Rollout needs Riccati feedback, exact dynamics and merit acceptance.',
    trust: 'Trust regions require a QP or LP with a linear step.',
    damping: 'LM damping needs exact or Gauss–Newton curvature and a linear system.',
    direct: 'Direct inequalities require a QP or LP.',
    qp: 'A QP needs exact constraints and a linear step.',
    lp: 'An LP needs exact constraints, a linear step and a trust region.',
    lbfgs: 'L-BFGS couples stages, so Riccati cannot use it.',
    zero: 'Zero curvature needs a trust region to bound the step.',
    cholesky: 'Ordinary Cholesky needs penalized equalities in this example.'
  };

  function base() {
    return current.choices.replace('auto', layout.value === 'ocp' ? 'riccati' : 'ldl').split(' ');
  }

  function differences(from, to) {
    const changes = [];
    fields.forEach((field, i) => {
      if (from[i] !== to[i]) changes.push(`${labels[from[i]]} → ${labels[to[i]]}`);
    });
    hidden.forEach((field, i) => {
      const before = modes[from[6]][i];
      const after = modes[to[6]][i];
      if (before !== after) changes.push(`${field} → ${modeNames[after]}`);
    });
    return changes;
  }

  // Pick the closest accepted combination. Prefer preserving visible settings
  // when two proposals would change the same number of fields.
  function propose(key) {
    let best;
    for (const {layouts, values} of rows) {
      if (!layouts.includes(layout.value) || !values.slice(0, 6).includes(key)) continue;
      const changes = differences(selected, values);
      const score = 10 * changes.length + fields.filter((_, i) => selected[i] !== values[i]).length;
      if (!best || score < best.score) best = {values, changes, score, key};
    }
    return best;
  }

  function snippet() {
    const lines = [`auto c = slop::presets::${current.preset}();`];
    const start = [...presetValues];
    if (current.name === 'iLQR') start[0] = 'exact';
    fields.forEach((field, i) => {
      const key = selected[i];
      let args = '';
      if (key === 'lp') args = '.equality_step = true';
      if (i === 1 && override) {
        const type = key === 'qp' ? 'QpBackendType' : 'LdlBackend';
        args = `.backend = slop::${type}::k${override}`;
      }
      if (start[i] !== key || args) lines.push(`c.${field} = slop::${types[key]}{${args}};`);
    });
    hidden.forEach((field, i) => {
      const type = modes[selected[6]][i];
      if (modes[start[6]][i] !== type) lines.push(`c.${field} = slop::${type}{};`);
    });
    return lines.join('\n');
  }

  // Match ResolveAuto in check_config.cc and MakeQpStepSolver in qp_step.cc.
  function updateSolver(n) {
    const solver = selected[1];
    const ocp = layout.value === 'ocp';
    const dense = layout.value === 'dense';
    const limit = dense ? 300 : 100;
    const small = n <= limit;
    const qp = solver === 'qp';
    const ldl = solver === 'ldl';
    const allowed = qp ? ['Daqp', 'Piqp', 'Interior'] : ldl ? ['Dense', 'Mumps'] : [];
    const auto = qp ? (small ? 'Daqp' : ocp ? 'Interior' : 'Piqp')
                    : (dense || n <= 50 ? 'Dense' : 'Mumps');
    const active = override || auto;
    const inner = ocp ? 'Riccati' : small ? 'Dense LDLᵀ' : 'Sparse LDLᵀ';
    backend.closest('label').hidden = !allowed.length;
    find('.solver-choice').classList.toggle('fixed', !allowed.length);
    find('#solver-label').textContent = qp ? 'QP solver' : 'LDLᵀ solver';
    backend.replaceChildren(new Option('Auto · ' + names[auto], ''));
    for (const key of allowed) backend.add(new Option(names[key], key));
    backend.value = override;
    backend.disabled = !allowed.length;
    choice('ldl').textContent = ldl ? names[active] : 'LDLᵀ';
    find('#qp-name').textContent = qp ? names[active] : 'Auto';
    let note;
    if (qp) {
      note = `Auto uses DAQP up to ${limit} variables, then ${ocp ? 'interior point with Riccati' : 'PIQP'}. All three QP solvers remain available.`;
    } else if (ldl) {
      note = dense ? 'Auto uses dense LDLᵀ at every size.' :
          'Auto uses dense LDLᵀ through 50 variables, then sparse LDLᵀ.';
    } else if (solver === 'riccati') {
      note = selected[2] === 'rollout' ? 'The rollout needs feedback gains from Riccati.' :
          'Riccati solves the staged system. Select LDLᵀ to factor it as one matrix.';
    } else if (solver === 'lp') {
      note = 'HiGHS solves the linear program. An equality step follows on the active set.';
    } else {
      note = 'Cholesky uses a positive definite system. The example penalizes equalities.';
    }
    if (solver === 'ldl' && !dense && !ocp && n > 50 && current.preset === 'LevenbergMarquardt') {
      note += ' Above 60% independently eliminable variables the preset can use Schur instead.';
    }
    find('#note').textContent = note;
    if (!allowed.length) return labels[solver];
    const name = active === 'Interior' ? 'Interior point → ' + inner : names[active];
    return (qp ? 'QP → ' : '') + name + (override ? ' (override)' : ' (default)');
  }

  function preview(message, proposal) {
    pending = proposal;
    find('#changes').textContent = message;
    if (proposal) {
      const list = document.createElement('ul');
      for (const change of proposal.changes) {
        const item = document.createElement('li');
        item.textContent = change;
        list.append(item);
      }
      find('#changes').append(list);
    }
    find('#apply').hidden = find('#cancel').hidden = !pending;
    for (const el of options) el.classList.toggle('pending', el.dataset.choice === pending?.key);
  }

  function apply(proposal) {
    if (selected[1] !== proposal.values[1]) override = '';
    selected = proposal.values;
    render(proposal.changes.join(' · '));
  }

  function choose(key) {
    const proposal = propose(key);
    if (!proposal) return preview(unavailable[key]);
    if (!proposal.changes.length) return preview(labels[key] + ' is already selected.');
    if (proposal.changes.length === 1) return apply(proposal);
    preview(requirements[key] || `Use ${labels[key]} with these changes?`, proposal);
    find('#apply').focus();
  }

  function render(message) {
    const ocp = layout.value === 'ocp';
    const n = updateSize(ocp);
    const route = updateSolver(n);
    const custom = differences(presetValues, selected).length > 0 || !!override;
    const name = custom ? 'Custom' : current.name;
    for (const e of examples) {
      e.button.disabled = e.preset === 'Ddp' && !ocp;
      e.button.setAttribute('aria-pressed', !custom && e === current);
    }
    for (const el of options) {
      const key = el.dataset.choice;
      const proposal = propose(key);
      const count = proposal?.changes.length;
      const state = !proposal ? 'unavailable' : count === 0 ? 'chosen' :
          count === 1 ? 'available' : 'linked';
      el.setAttribute('class', 'option ' + state);
      el.setAttribute('aria-pressed', state === 'chosen');
      el.setAttribute('aria-disabled', !proposal);
      const hint = !proposal ? unavailable[key] : count > 1 ? proposal.changes.join(', ') : labels[key];
      el.setAttribute('aria-label', labels[key] + (hint === labels[key] ? '' : '. ' + hint));
      el.querySelector('title').textContent = hint;
    }
    const short = name === 'Levenberg–Marquardt' ? 'LM' : name;
    find('#wheel-name').textContent = short;
    find('#wheel-name').setAttribute('font-size', short.length > 10 ? 20 : 27);
    find('#wheel-title').textContent = name + ' solver settings';
    find('#route').textContent = name + ' → ' + route;
    find('#availability').textContent = ocp ? 'All seven examples are available.' :
        'DDP and iLQR need stages.' + (layout.value === 'sparse' ? ' Full BFGS needs a dense or staged layout.' : '');
    find('#reset').textContent = 'Reset to ' + current.name;
    find('#reset').disabled = !custom;
    find('pre').textContent = snippet();
    find('#description').textContent = custom ? 'Changes from ' + current.name +
        ' appear in the code above.' : current.text;
    preview(message || 'Select a white wedge to switch, or an amber wedge to preview the changes.');
  }

  function reset(example, message) {
    current = example;
    selected = presetValues = base();
    override = '';
    render(message);
  }

  find('#solver-wheel').setAttribute('role', 'group');
  for (const el of options) {
    el.setAttribute('role', 'button');
    el.setAttribute('tabindex', '0');
    el.prepend(document.createElementNS('http://www.w3.org/2000/svg', 'title'));
    el.addEventListener('click', () => choose(el.dataset.choice));
    el.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        choose(el.dataset.choice);
      }
    });
  }
  function finish(accept) {
    const key = pending.key;
    if (accept) apply(pending);
    else preview('Kept the current settings.');
    find(`[data-choice="${key}"]`).focus({preventScroll: true});
  }
  find('#apply').onclick = () => finish(true);
  find('#cancel').onclick = () => finish(false);
  root.addEventListener('keydown', e => {
    if (pending && e.key === 'Escape') finish(false);
  });
  find('#reset').onclick = () => reset(current);
  backend.onchange = () => {
    override = backend.value;
    render();
  };
  for (const e of examples) {
    e.button = document.createElement('button');
    e.button.type = 'button';
    e.button.textContent = e.name;
    e.button.addEventListener('click', () => reset(e));
    find('.algorithms').append(e.button);
  }
  layout.onchange = () => {
    if (layout.value !== 'ocp' && current.preset === 'Ddp') {
      reset(filter, 'Switched to Filter SQP because DDP and iLQR need stages.');
    } else {
      const edited = override || differences(presetValues, selected).length;
      const fits = rows.some(r => r.layouts.includes(layout.value) && r.values.join() === selected.join());
      if (edited && fits) {
        presetValues = base();
        render('Kept your settings on the new layout.');
      } else {
        reset(current, edited ? 'This combination needs the previous layout. Restored the preset.' :
            'Using the preset defaults for this layout.');
      }
    }
  };
  find('#cost').onchange = () => render('The objective changed. The same settings are available.');
  size.oninput = () => { if (size.checkValidity()) render('Size affects defaults, not compatibility.'); };
  size.onchange = () => { if (!size.checkValidity()) render(); };
  reset(current);
  for (const selector of ['.model', '.solver-choice', '.key', '.proposal', 'pre']) find(selector).hidden = false;
});
