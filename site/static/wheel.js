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
      text: 'iLQR uses Gauss–Newton curvature and skips second derivatives of the dynamics.' },
    { name: 'Filter SQP', preset: 'FilterSqp', choices: 'exact qp linear trust filter direct restore',
      text: 'A filter compares cost and constraint violation when deciding whether to accept the QP step.' },
    { name: 'Funnel SQP', preset: 'FunnelSqp', choices: 'exact qp linear trust funnel direct restore',
      text: 'Only the acceptance test changes from Filter SQP. A funnel sets an upper limit on constraint violation.' },
    { name: 'Interior point', preset: 'InteriorPoint', choices: 'exact auto linear line filter barrier restore',
      text: 'A barrier handles inequalities. A filter judges trial steps during the line search.' },
    { name: 'Proximal AL', preset: 'ProximalAl', choices: 'exact auto linear line merit al proximal',
      text: 'On a staged problem this ProxDDP-style preset applies an augmented Lagrangian to dynamics as well as other constraints and takes a linear step.' },
    { name: 'Levenberg–Marquardt', preset: 'LevenbergMarquardt', choices: 'gn auto linear damping merit al penalty',
      text: 'Levenberg–Marquardt damps the Gauss–Newton step. An augmented Lagrangian handles constraints.' }
  ];

  const size = find('#size');
  const backend = find('#backend');
  const layout = find('#layout');
  const filter = examples.find(e => e.preset === 'FilterSqp');
  let current = examples.find(e => e.name === 'DDP');
  const gradual = find('#gradual');
  const boxes = find('#boxes');
  let variables = size.valueAsNumber;
  let selected;
  let presetValues;
  let override = '';
  const names = {Daqp: 'DAQP', Piqp: 'PIQP', Interior: 'Interior point',
                 Riccati: 'Riccati', Dense: 'Dense LDLᵀ', Mumps: 'Sparse LDLᵀ'};

  function updateRollout() {
    const rollout = selected[2] === 'rollout';
    find('#rollout-option').hidden = !rollout;
    if (!rollout) {
      gradual.checked = boxes.checked = false;
      find('#rollout-option').open = false;
    }
    choice('rollout').textContent = gradual.checked ? 'Gradual rollout' : labels.rollout;
    choice('al').textContent = boxes.checked ? 'AL + box QP' : labels.al;
    const target = boxed(selected);
    boxes.disabled = !isValid(target);
    find('#box-note').textContent = boxes.disabled ? boxReason() : boxes.checked ?
        'A box QP limits controls in the backward pass. The rollout clamps after feedback. An augmented Lagrangian still handles state and path constraints.' : '';
    find('#gap-note').textContent = gradual.checked ?
        'Keep the initial state guesses and reduce the gaps between predicted and guessed states over successive iterations.' :
        'By default, slop simulates the initial controls to get a consistent trajectory.';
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
  const options = [...root.querySelectorAll('[data-choice]')];
  const labels = Object.fromEntries(options.map(el => [el.dataset.choice, el.querySelector('text').textContent]));
  labels.qp = 'QP';
  const unavailable = {
    riccati: 'Riccati needs stages.',
    rollout: 'A nonlinear rollout needs a staged control problem.',
    bfgs: 'Full BFGS fills a sparse Hessian. Try L-BFGS.',
    cholesky: 'Ordinary Cholesky cannot handle the exact dynamics of a staged problem.'
  };

  // The table marks layouts that take a combination only up to 100 variables.
  const fits = row => row.layouts.includes(layout.value) ||
      (variables <= 100 && row.layouts.includes(layout.value + '-small'));
  const isValid = values => rows.some(r => fits(r) && r.values.join() === values.join());

  // The table lists a rollout with hard control bounds as a step of its own.
  const boxed = values => values.map(v => v === 'rollout' ? 'box' : v);

  function boxReason() {
    const [, , , mechanism, , inequalities, mode] = selected;
    if (mode !== 'penalty') return 'Box-DDP needs penalized equalities and no restoration. Start from the DDP preset.';
    if (mechanism !== 'line') return 'Box-DDP needs a line search.';
    if (inequalities !== 'al') return 'Box-DDP needs an augmented Lagrangian for the other constraints.';
    return 'Box-DDP is incompatible with the current configuration.';
  }

  // Only explain a rejection here. The CheckConfig table decides compatibility.
  function reason(key) {
    const [curvature, solver, step, , acceptance, , mode] = selected;
    const constrained = solver === 'qp' || solver === 'lp';
    const rollout = 'A nonlinear rollout needs feedback gains from Riccati.';
    const direct = 'Direct inequalities need a QP or LP solver.';
    const damping = 'LM damping needs Gauss–Newton or exact curvature.';
    const coupling = 'L-BFGS couples stages. Riccati needs separate curvature blocks for each stage.';
    const lowRank = 'On this layout, L-BFGS with a QP needs at most 100 variables.';
    switch (key) {
      case 'bfgs': return damping;
      case 'lbfgs':
        if (solver === 'qp') return lowRank;
        return solver === 'riccati' ? coupling : damping;
      case 'zero': return 'With zero curvature, a trust region must bound the step.';
      case 'riccati': return curvature === 'lbfgs' ? coupling : direct;
      case 'ldl': return step === 'rollout' ? rollout : direct;
      case 'cholesky': return constrained ? direct :
          'Exact equalities give an indefinite system. Ordinary Cholesky needs a positive definite one.';
      case 'qp':
        if (curvature === 'lbfgs' && solver === 'lp') return lowRank;
        return 'A QP handles inequalities directly. Filter SQP starts with that setup.';
      case 'lp': return 'An LP needs a trust region to bound the step.';
      case 'rollout':
        if (solver !== 'riccati') return rollout;
        if (mode === 'proximal') return 'A rollout enforces the dynamics exactly. Proximal AL penalizes errors in the dynamics.';
        return 'A nonlinear rollout uses a merit function to accept the step.';
      case 'line': return solver === 'lp' ? 'An LP needs a trust region to bound the step.' :
          'Zero curvature needs a trust region to bound the step.';
      case 'trust': return 'Trust regions require a QP or LP. Try the Filter SQP preset.';
      case 'damping':
        if (boxes.checked) return 'Box-DDP needs a line search.';
        return constrained ? 'LM damping acts on a linear system. It cannot damp a QP or LP here.' : damping;
      case 'filter':
      case 'funnel':
        if (step === 'rollout') return 'A nonlinear rollout uses a merit function to accept the step.';
        return mode === 'restore' || mode === 'exact' ?
            'A filter or funnel needs a way to restore feasibility after rejected steps.' :
            'Penalized equalities need a merit function to judge the step.';
      case 'al':
        if (acceptance !== 'merit') return 'Penalized inequalities need a merit function to judge the step.';
        if (!constrained) return 'Feasibility restoration cannot handle penalized inequalities here.';
        // Fall through to the direct inequality rule.
      case 'barrier':
        if (boxes.checked) return 'Box-DDP needs an augmented Lagrangian for the other constraints.';
        return 'QP and LP solvers handle inequalities directly.';
      case 'direct': return direct;
      default: return 'This setting is incompatible with the current configuration.';
    }
  }

  function base() {
    return current.choices.replace('auto', layout.value === 'ocp' ? 'riccati' : 'ldl').split(' ');
  }

  // Match all other fields, including the preset's off-wheel settings.
  function alternative(key) {
    const candidates = rows.filter(r => fits(r) && r.values.slice(0, 6).includes(key));
    if (!candidates.length) return {state: 'unavailable', hint: unavailable[key]};
    if (selected.slice(0, 6).includes(key)) return {state: 'chosen', hint: labels[key] + ' is selected.'};
    const target = selected.map((v, i) => i < 6 && candidates[0].values[i] === key ? key : v);
    if (isValid(boxes.checked ? boxed(target) : target)) return {state: 'available', values: target, hint: 'Use ' + labels[key]};
    return {state: 'blocked', hint: reason(key)};
  }

  function edited() {
    return gradual.checked || boxes.checked || !!override || selected.some((key, i) => key !== presetValues[i]);
  }

  function snippet() {
    const lines = [`auto config = slop::presets::${current.preset}();`];
    const start = [...presetValues];
    if (current.name === 'iLQR') start[0] = 'exact';
    fields.forEach((field, i) => {
      const key = selected[i];
      let args = '';
      if (key === 'rollout') {
        args = [gradual.checked && '.close_gaps_gradually = true',
                boxes.checked && '.box_controls = true'].filter(Boolean).join(', ');
      }
      if (key === 'line' && boxes.checked && start[i] !== key) args = '.max_corrections = 0';
      if (key === 'lp') args = '.equality_step = true';
      if (i === 1 && override) {
        const type = key === 'qp' ? 'QpBackendType' : 'LdlBackend';
        args = `.backend = slop::${type}::k${override}`;
      }
      if (start[i] !== key || args) lines.push(`config.${field} = slop::${types[key]}{${args}};`);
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
    // CheckSqpRules refuses L-BFGS in an interior point QP with stages.
    const interior = !(ocp && selected[0] === 'lbfgs');
    const allowed = qp ? ['Daqp', 'Piqp', ...(interior ? ['Interior'] : [])] : ldl ? ['Dense', 'Mumps'] : [];
    if (!allowed.includes(override)) override = '';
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
      note = `Auto uses DAQP up to ${limit} variables, then ${ocp ? 'interior point with Riccati' : 'PIQP'}. ${interior ? 'All three QP solvers remain available.' : 'With L-BFGS and stages, only DAQP and PIQP are available.'}`;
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

  function choose(key) {
    const {values, hint} = alternative(key);
    if (!values) {
      find('#explanation').textContent = hint;
      return;
    }
    if (selected[1] !== values[1]) override = '';
    selected = values;
    render(key === 'gn' && current.name === 'DDP' && selected[2] === 'rollout' ?
        'Gauss–Newton drops second derivatives of the dynamics. This gives the iLQR curvature model.' :
        labels[key] + ' selected.');
  }

  function render(message) {
    const ocp = layout.value === 'ocp';
    find('#unit').textContent = ocp ? 'Variables across all stages' : 'Variables';
    if (size.checkValidity()) variables = size.valueAsNumber;
    updateRollout();
    const route = updateSolver(variables);
    const custom = edited();
    // DDP and iLQR share a C++ preset. Other presets can differ in fields
    // outside the wheel even when all six wedges match.
    const equivalent = !custom ? current : examples.find(e =>
        !override && e.preset === current.preset && e.choices === selected.join(' '));
    const match = gradual.checked || boxes.checked ? null : equivalent;
    const name = equivalent?.preset === 'Ddp' ?
        (boxes.checked ? 'Box-' : '') + (gradual.checked ? 'FDDP' : equivalent.name) : match?.name || 'Custom';
    for (const e of examples) {
      e.button.disabled = e.preset === 'Ddp' && !ocp;
      e.button.setAttribute('aria-pressed', e === match);
    }
    for (const el of options) {
      const key = el.dataset.choice;
      const {state, hint} = alternative(key);
      el.setAttribute('class', 'option ' + state);
      el.setAttribute('aria-pressed', state === 'chosen');
      el.setAttribute('aria-label', labels[key] + (hint === labels[key] ? '' : '. ' + hint));
      el.querySelector('title').textContent = hint;
    }
    const short = name === 'Levenberg–Marquardt' ? 'LM' : name;
    find('#wheel-name').textContent = short;
    find('#wheel-name').setAttribute('font-size', short.length > 8 ? 20 : 27);
    find('#wheel-title').textContent = name + ' solver settings';
    find('#route').textContent = name + ' → ' + route;
    find('#availability').textContent = ocp ? '' :
        'DDP and iLQR need stages.' + (layout.value === 'sparse' ? ' Full BFGS needs a dense or staged layout.' : '');
    find('#reset').textContent = 'Reset to ' + current.name;
    find('#reset').disabled = !custom;
    find('pre').textContent = snippet();
    find('#description').textContent = match?.text || '';
    find('#explanation').textContent = message ||
        'Select a white wedge to switch. Select an amber or gray wedge to see why it’s unavailable.';
  }

  function reset(example, message) {
    current = example;
    selected = presetValues = base();
    gradual.checked = boxes.checked = false;
    find('#rollout-option').open = false;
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
      if (edited() && isValid(selected)) {
        presetValues = base();
        render('Kept your settings on the new layout.');
      } else {
        reset(current, edited() ? 'This combination needs the previous layout. Restored the preset.' :
            'Using the preset defaults for this layout.');
      }
    }
  };
  gradual.onchange = boxes.onchange = () => render();
  size.oninput = () => {
    if (!size.checkValidity()) return;
    variables = size.valueAsNumber;
    if (!isValid(boxes.checked ? boxed(selected) : selected)) {
      reset(current, 'On this layout, L-BFGS with a QP needs at most 100 variables. Restored the preset.');
      return;
    }
    const bySize = selected[1] === 'qp' || (selected[1] === 'ldl' && layout.value !== 'dense');
    render(selected[1] === 'qp' && layout.value !== 'dense' ?
        'Size affects the default solver. L-BFGS with a QP needs at most 100 variables.' : bySize ? 'Size affects the default solver. The same choices remain available.' :
        'The variable count does not affect this solver choice.');
  };
  size.onchange = () => { if (!size.checkValidity()) size.value = variables; };
  reset(current);
  for (const selector of ['.model', '.solver-choice', '.key', '.feedback', 'pre']) find(selector).hidden = false;
});
