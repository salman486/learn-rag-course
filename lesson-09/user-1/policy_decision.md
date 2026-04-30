# Production Policy: When to Enable LLM Listwise Rerank for Support Tickets

## What the eval told us
<!-- TODO: fill in after running the A/B. Include the per-mode aggregates
     (faithfulness + context_precision) and the average retrieval latency
     for both baseline and rerank. Cite at least one specific query where
     rerank changed the ranking — what did baseline retrieve, what did
     rerank surface, and which was right? -->

## Routing decision
<!-- TODO: which queries get LLM rerank in production? What's the trigger?
     Some options to weigh:
       - always-on for the rerank corpus (simple but slow)
       - flag-driven (a query type or category sends the request to rerank)
       - tier-driven (enterprise traffic gets rerank, free does not)
       - confidence-driven (rerank only when cross-encoder top-1 score is below X)
     Pick one. Justify. -->

## Cost/latency tradeoff
<!-- TODO: how much slower is rerank vs baseline (mean and p95 latency)?
     For which use cases is the latency worth the precision lift?
     Identify at least one query in your run where rerank wins on
     context_precision AND adds more than 2 seconds — that's the
     concrete tension this policy has to resolve. -->

## What I'd do differently next iteration
<!-- TODO: -->
