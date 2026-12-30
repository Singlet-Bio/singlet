# singlet

**Find, load, and analyze the public single-cell RNA-seq studies of singlet.bio in Python.**

Singlet reprocesses public single-cell RNA-seq studies into a uniform,
analysis-ready atlas. You work with GEO accessions (`GSE…` / `GSM…`), and everything loads as
[AnnData](https://anndata.readthedocs.io/), ready for scanpy or PyTorch.

Data is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and code under MIT. Downloads need no
account; a free API key raises the daily limit. To cite singlet.bio and this package, see [How to cite](citing.md).

```{include} ../python/README.md
:start-after: "## Install"
:end-before: "## Natural-language search"
```

See the [full README on GitHub](https://github.com/Singlet-Bio/singlet/blob/main/python/README.md)
for natural-language search, the offline catalog snapshot, export formats,
the PyTorch extra and the local MCP server.

```{toctree}
:hidden:
:maxdepth: 2

installation
api
citing
GitHub <https://github.com/Singlet-Bio/singlet>
Data catalog <https://singlet.bio>
```
