# Serving the tuned model to agents

The tuned model is T5-small + LoRA (this run), stored in `models/tuned/`.
It is a text-to-text model: input is a short note, output is a one-line summary.

## Magnitude

Call shape: POST a JSON body with `model` = `t11-day07-tuned`, `inputs` = the
ops note text, `max_new_tokens` = 64, `num_beams` = 2. Response is the
generated summary string.

Timeout: 30 seconds per request. If the call exceeds the timeout, treat it
as a failure and use the fallback.

## Sastra

Call shape: a single completion request with the prompt
`summarize: <note>` and `max_tokens` = 64. Response is the generated
summary string.

Timeout: 30 seconds per request. If the call exceeds the timeout, treat it
as a failure and use the fallback.

## Fallback

If either engine times out or returns an error, fall back to the baseline
pretrained T5-small summary (or, if that is unavailable, return the first
sentence of the input note). Log the fallback so the miss is visible.
