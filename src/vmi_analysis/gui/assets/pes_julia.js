// Resize only displayed Julia plots. The default Plotly observer also fires
// while a tab or a results container is being removed.
window.vmiObserveJuliaPesPlot = (component) => {
  const graph = component?.$el;
  if (!graph?.isConnected) return;
  const resize = () => {
    const width = graph.clientWidth;
    if (!width || !graph._fullLayout || width === graph._fullLayout.width) return;
    component.Plotly.relayout(graph, {width});
  };
  if (!graph.vmiJuliaResizeObserver) {
    const observer = new ResizeObserver(() => {
      if (graph.isConnected) resize();
      else observer.disconnect();
    });
    graph.vmiJuliaResizeObserver = observer;
    observer.observe(graph);
  }
  // React can reset the canvas width even when the observed element has not resized.
  resize();
};
