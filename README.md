# VMI Analysis

VMI Analysis is a scientific workbench for electron and ion velocity-map imaging. It covers image processing, circularization, photoelectron spectra, and Timepix3 time-of-flight and momentum analysis. Run analyses from the panels or review and approve proposals from the embedded Agent.

## Run locally

Install Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from the checkout.

```sh
uv sync
uv run vmi-analysis
```

Open [localhost:13517](http://localhost:13517). See the [Windows installation guide](packaging/windows/README.md) for the installer, or the [shared-server guide](docs/shared-server.md) for multi-user setup and desktop client connections.

## Documentation

- [User manual](docs/manual.pdf) and [Workbench panel index](docs/manual.pdf#nameddest=section.5)
- [Centroiding](docs/manual.pdf#nameddest=subsection.5.5)
- [Circularize checkpoint export](docs/manual.pdf#nameddest=subsection.5.8) and [Julia pBASEX setup, fitting, and uncertainties](docs/manual.pdf#nameddest=subsubsection.5.9.2)
- [Simultaneous Legendre-component fitting and troubleshooting](docs/manual.pdf#nameddest=subsubsection.5.9.3)
- [Timepix3 timewalk calibration and correction](docs/manual.pdf#nameddest=subsubsection.5.10.1)
- [Run a panel with the Agent](docs/manual.pdf#nameddest=subsection.3.9), [supported operations](docs/agent-first-design.md#agent-capabilities), and [bundled skills](docs/agent-first-design.md#bundled-skills)
- [Prepare a VMI scan report](docs/manual.pdf#nameddest=subsection.3.12) with `/skill:vmi-scan-report` or [convert a verified report to PowerPoint](docs/agent-first-design.md#vmi-scan-reports)
- [Architecture](docs/architecture.md), [panel development](docs/panel-development.md), and [contributing](CONTRIBUTING.md)

## License

VMI Analysis uses the [Apache License, Version 2.0](LICENSE).
