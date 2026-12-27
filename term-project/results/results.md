# Evaluation results

| Metric | baseline-3b | baseline-gemini | tools-3b | tools-gemini |
|---|---|---|---|---|
| questions | 60 | 60 | 60 | 60 |
| graded | 60 | 60 | 60 | 60 |
| accuracy | 36.7% | 46.7% | 61.7% | 93.3% |
| ci_low | 25.6% | 34.6% | 49.0% | 84.1% |
| ci_high | 49.3% | 59.1% | 72.9% | 97.4% |
| acc_counting | 0.0% | 6.7% | 86.7% | 100.0% |
| acc_lookup | 33.3% | 50.0% | 66.7% | 100.0% |
| acc_knowledge | 66.7% | 75.0% | 66.7% | 100.0% |
| acc_mixed | 16.7% | 25.0% | 8.3% | 66.7% |
| acc_unanswerable | 88.9% | 100.0% | 77.8% | 100.0% |
| hallucination_rate | 8.3% | 8.3% | 6.7% | 1.7% |
| false_refusal_rate | 23.5% | 39.2% | 15.7% | 0.0% |
| format_ok_rate | 98.3% | 100.0% | 70.0% | 100.0% |
| judge_correctness | 33.3% | 50.0% | 29.2% | 83.3% |
| faithfulness | 45.8% | 91.7% | 66.7% | 95.8% |
| latency_avg_s | 53.0 | 0.9 | 10.9 | 2.0 |
| latency_p95_s | 61.9 | 1.0 | 23.9 | 3.5 |
| input_tokens_avg | 3238 | 4353 | 2997 | 4300 |
| output_tokens_avg | 62 | 78 | 61 | 105 |
| llm_calls_avg | 1.0 | 1.0 | 1.9 | 2.4 |
| cost_per_1000_queries_usd | $0.066 | $1.501 | $0.061 | $1.554 |
| tool_selection_accuracy | – | – | 98.0% | 100.0% |
| tool_parameter_accuracy | – | – | 86.0% | 94.7% |
| tool_execution_success | – | – | 90.3% | 100.0% |
| unnecessary_call_rate | – | – | 0.0% | 2.7% |
| malformed_call_rate | – | – | 12.5% | 0.0% |
| robustness_questions | – | – | 18 | 18 |
| all_wordings_correct | – | – | 61.1% | 100.0% |
| same_result_all_wordings | – | – | 72.2% | 100.0% |

## Errors by type

| Error type | baseline-3b | baseline-gemini | tools-3b | tools-gemini |
|---|---|---|---|---|
| answered the unanswerable | 1 | 0 | 2 | 0 |
| malformed tool call | 0 | 0 | 2 | 0 |
| refused an answerable question | 12 | 20 | 8 | 0 |
| right data, wrong answer | 0 | 0 | 5 | 3 |
| wrong answer | 25 | 12 | 0 | 0 |
| wrong tool parameters | 0 | 0 | 6 | 1 |

Human check of the judge: agreement on 19 of 20 answers.

Costs are estimates from token counts and list prices; the project itself used free tiers and local models.
