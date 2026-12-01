"""Cost envelope for a live run from measured prompt sizes (chars/4 token heuristic) and ASSUMED output length.
Prices are inputs, not facts: pass the current per million token prices from the provider pricing page.
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run-dir", default="results/dryrun")
ap.add_argument("--in-price", type=float, required=True)
ap.add_argument("--out-price", type=float, required=True)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--max-attempts", type=int, default=3)
ap.add_argument("--out-tokens", type=int, default=800, help="assumed tokens per response (full module plus JSON)")
ap.add_argument("--parse-retry-rate", type=float, default=0.05)
a = ap.parse_args()
calls = [json.loads(l) for l in open(f"{a.dry_run_dir}/calls.jsonl")]
mean_in = {c: sum(x["input_tokens"] for x in calls if x["condition"] == c) / max(1, sum(1 for x in calls if x["condition"] == c)) for c in "BCDS"}
n = 19 * a.reps
def cost(calls_D):
    k = 1 + a.parse_retry_rate
    tot_calls = {"B": n, "C": n, "D": n * calls_D, "S": n * calls_D}
    inp = sum(tot_calls[c] * mean_in[c] for c in tot_calls) * k
    out = sum(tot_calls.values()) * a.out_tokens * k
    return sum(tot_calls.values()) * k, inp, out, (inp * a.in_price + out * a.out_price) / 1e6
for label, cd in [("low (D and S use 1 call)", 1), ("high (D and S use all attempts)", a.max_attempts)]:
    c, i, o, usd = cost(cd)
    print(f"{label}: ~{c:.0f} calls, ~{i/1e6:.2f}M input tokens, ~{o/1e6:.2f}M output tokens, ~${usd:.2f}")
