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
      text: 'iLQR uses Gauss–Newton curvature and skips second derivatives of the dynamics.' },
    { name: 'Filter SQP', preset: 'FilterSqp', choices: 'exact linear trust filter direct',
      text: 'A filter compares cost and constraint violation when deciding whether to accept the QP step.' },
    { name: 'Funnel SQP', preset: 'FunnelSqp', choices: 'exact linear trust funnel direct',
      text: 'Only the acceptance test changes from Filter SQP. A funnel sets an upper limit on constraint violation.' },
    { name: 'Interior point', preset: 'InteriorPoint', choices: 'exact linear line filter barrier',
      text: 'A barrier handles inequalities. A filter judges trial steps during the line search.' },
    { name: 'Proximal AL', preset: 'ProximalAl', choices: 'exact linear line merit al',
      text: 'On a staged problem this ProxDDP-style preset applies an augmented Lagrangian to dynamics as well as other constraints and takes a linear step.' },
    { name: 'Levenberg–Marquardt', preset: 'LevenbergMarquardt', choices: 'gn linear damping merit al',
      text: 'Levenberg–Marquardt damps the Gauss–Newton step. An augmented Lagrangian handles constraints.' }
  ];

  // Match ResolveAuto in check_config.cc and UsesDenseQp in qp_step.cc.
  // The sparse example assumes no large independent block for Schur elimination.
  function show(example) {
    const layout = find('#layout').value;
    const ocp = layout === 'ocp';
    const dense = layout === 'dense';
    const leastSquares = find('#cost').value === 'ls';
    const n = Number(find('#size').value);
    for (const e of examples) {
      e.button.disabled = (e.preset === 'Ddp' && !ocp) ||
          (e.preset === 'LevenbergMarquardt' && !leastSquares);
    }
    if (example.button.disabled) example = examples.find(e => e.preset === 'FilterSqp');
    current = example;
    for (const e of examples) e.button.setAttribute('aria-pressed', e === current);

    const {name, preset, choices, text} = current;
    const ddp = preset === 'Ddp';
    find('#rollout-options').hidden = !ddp;
    const gradual = ddp && find('#gradual').checked;
    const boxes = ddp && find('#boxes').checked;
    const sqp = preset.endsWith('Sqp');
    const denseQP = n <= (dense ? 300 : 100);
    const denseLdl = dense || n <= 50;
    const qp = denseQP ? 'DAQP' : ocp ? 'Interior-point QP → Riccati recursion' : 'PIQP';
    const linear = ocp ? 'Riccati recursion' : denseLdl ? 'Dense LDLᵀ' : 'Sparse LDLᵀ (MUMPS)';
    choice('qp').textContent = 'QP → ' + (denseQP ? 'DAQP' : ocp ? 'Riccati' : 'PIQP');
    choice('ldl').textContent = ocp ? 'LDLᵀ' : denseLdl ? 'Dense LDLᵀ' : 'Sparse LDLᵀ';
    choice('rollout').textContent = gradual ? 'Gradual rollout' : 'Nonlinear rollout';
    choice('al').textContent = boxes ? 'AL + box QP' : 'Augmented Lagrangian';
    const selected = new Set(choices.split(' '));
    selected.add(sqp ? 'qp' : ocp ? 'riccati' : 'ldl');
    for (const option of root.querySelectorAll('[data-choice]')) {
      const key = option.dataset.choice;
      option.classList.toggle('chosen', selected.has(key));
      option.classList.toggle('unavailable', (!ocp && ['riccati', 'rollout'].includes(key)) ||
                            (layout === 'sparse' && key === 'bfgs'));
    }
    const variant = (boxes ? 'Box-' : '') + (gradual && name === 'DDP' ? 'FDDP' : name);
    const label = name === 'Levenberg–Marquardt' ? 'LM' : variant;
    find('#wheel-name').textContent = label;
    find('#wheel-name').setAttribute('font-size', label.length > 8 ? 20 : 27);
    const settings = Array.from(root.querySelectorAll('.chosen text'), el => el.textContent);
    find('#wheel-title').textContent = [variant, ...settings].join(', ');
    find('#route').textContent = variant + ' → ' + (sqp ? qp : linear);
    let note;
    if (sqp) {
      if (denseQP) note = 'The QP is small enough for a dense solve.';
      else if (ocp) note = 'The QP solver uses Riccati recursion for each Newton system.';
      else note = 'PIQP uses sparse arithmetic for this QP.';
    } else if (ocp) {
      note = 'Riccati recursion operates on dense blocks at each stage.';
    } else if (!dense && denseLdl) {
      note = 'At this size, slop factors the sparse problem as a dense system.';
    } else {
      note = 'The linear solver factors the system for the entire problem.';
    }
    find('#note').textContent = note;
    find('pre').textContent = `auto c = slop::presets::${preset}();` +
        (name === 'iLQR' ? '\nc.curvature = slop::GaussNewton{};' : '');
    const flags = [];
    let description = text;
    if (gradual) {
      flags.push('.close_gaps_gradually = true');
      description += ' Keep the guessed states and close dynamics gaps gradually.';
    }
    if (boxes) {
      flags.push('.box_controls = true');
      description += ' A box QP limits controls in the backward pass. The rollout clamps after feedback. An augmented Lagrangian still handles state and path constraints.';
    }
    if (flags.length) {
      find('pre').textContent += '\nc.step = slop::NonlinearRollout{\n    ' + flags.join(',\n    ') + '};';
    }
    if (label === 'LM' && layout === 'sparse' && !denseLdl) {
      description += ' This example assumes at most 60% of the step variables can be eliminated independently. Above that share, slop selects a Schur complement solver.';
    }
    if (!leastSquares) description += ' The LM example requires a least-squares objective.';
    find('#description').textContent = description;
  }

  let current = examples.find(e => e.preset === 'FilterSqp');
  for (const e of examples) {
    e.button = document.createElement('button');
    e.button.type = 'button';
    e.button.textContent = e.name;
    e.button.addEventListener('click', () => show(e));
    find('.algorithms').append(e.button);
  }
  root.addEventListener('change', () => show(current));
  show(current);
  find('.model').hidden = false;
  find('pre').hidden = false;
});
