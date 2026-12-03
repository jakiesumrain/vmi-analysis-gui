async ({ id, figure, alignDelayAxes, width = 1200 }) => {
  const { Plotly } = await import('nicegui-plotly');
  let source = figure ?? getElement(id)?.$el;
  if (!figure && !source?.classList.contains('js-plotly-plot')) {
    return { error: 'Wait for the plots to finish rendering, then try again.' };
  }
  if (alignDelayAxes && source.layout?.xaxis2?.matches === 'x') {
    // Give the delay comparison charts the same plot area on the slide.
    const layout = {
      ...source.layout,
      margin: { l: 88, r: 88, t: 110, b: 66, autoexpand: false },
    };
    for (const axis of ['xaxis', 'xaxis2', 'yaxis', 'yaxis2']) {
      if (layout[axis]) layout[axis] = { ...layout[axis], automargin: false };
    }
    source = { data: source.data, layout };
  }
  return {
    image: await Plotly.toImage(source, { format: 'png', width, height: 590 }),
  };
}
