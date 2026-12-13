async (component, settings) => {
  const graph = component.$el;
  const changes = {};
  for (const [name, options] of Object.entries(settings)) {
    for (const [key, value] of Object.entries(options)) {
      changes[`${name}.${key}`] = value;
    }
  }
  await component.Plotly.relayout(graph, changes);

  // Plotly's double-click and Reset axes button read the initial ranges.
  // Relayout changes the visible ranges but keeps those reset values.
  for (const [name, {range, autorange}] of Object.entries(settings)) {
    const axis = graph._fullLayout[name];
    axis._rangeInitial0 = range?.[0];
    axis._rangeInitial1 = range?.[1];
    axis._autorangeInitial = autorange;
  }
}
