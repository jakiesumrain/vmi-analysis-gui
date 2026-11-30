async (id) => {
  const plot = getElement(id)?.$el;
  if (!plot?.classList.contains('js-plotly-plot')) {
    return { error: 'Wait for the plots to finish rendering, then try again.' };
  }
  const { Plotly } = await import('nicegui-plotly');
  return {
    image: await Plotly.toImage(plot, { format: 'png', width: 1200, height: 590 }),
  };
}
