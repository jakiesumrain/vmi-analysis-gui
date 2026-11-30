async (id) => {
  const plot = getElement(id)?.$el;
  if (!plot?.classList.contains('js-plotly-plot')) {
    return { error: 'Wait for the plots to finish rendering, then try again.' };
  }
  const { Plotly } = await import('nicegui-plotly');
  let source = plot;
  if (plot.layout?.xaxis2?.matches === 'x') {
    // Give the delay comparison charts the same plot area on the slide.
    const layout = {
      ...plot.layout,
      margin: { l: 88, r: 88, t: 110, b: 66, autoexpand: false },
    };
    for (const axis of ['xaxis', 'xaxis2', 'yaxis', 'yaxis2']) {
      if (layout[axis]) layout[axis] = { ...layout[axis], automargin: false };
    }
    source = { data: plot.data, layout };
  }
  return {
    image: await Plotly.toImage(source, { format: 'png', width: 1200, height: 590 }),
  };
}
