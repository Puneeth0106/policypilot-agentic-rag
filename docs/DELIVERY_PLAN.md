# Three-day delivery plan

Plan three distinct work days. Open at most four substantive PRs, counting closed
PRs too. Three days are not a PR quota. Preserve the original Academy archive.

1. **Ingestion foundation:** import the supplied application with source credit;
   fix premature success metadata, empty inputs, ticker/accession path handling,
   invalid chunk windows and manifest truncation; add offline regressions and CI.
2. **Agent and retrieval:** inspect query planning, ticker scopes, citation
   validation and refusals; implement meaningful fixes and exercise agent paths
   with controlled providers. Expand runnable coverage based on observed gaps.
3. **Integration and delivery:** verify packaging and runtime entry points,
   strengthen integration/CI checks, document remaining limits and add a
   code-grounded architecture diagram if it helps explain the finished project.

Move to the next queued project after the third work day. Record any unfinished
scope and access limits. Do not add minor polish PRs to fill slots. Live cloud
deployment is a separate validation layer requiring configured services.
