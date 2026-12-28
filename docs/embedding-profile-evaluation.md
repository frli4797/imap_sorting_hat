# Evaluate the embedding profile offline

Run the [synthetic comparison](../scripts/evaluate_embedding_profile.py) from the source checkout after installing the package dependencies.

```sh
PYTHONPATH=src python -m scripts.evaluate_embedding_profile
```

The command creates 56 synthetic records and prints a JSON report. It reads no mailbox, account registry, backup or provider credentials. It uses local hashed text features to exercise the registry forest and confidence rules. The scores describe the fixture and this proxy. They provide no estimate of provider embedding quality.

## Compare the input

Both current references use the existing registry formatters. One clips the stored body to 8,192 Unicode characters. The other clips the headers, subject and stored body together to the same limit.

The candidate includes the subject once. On decoded records it removes the exact parser prefix when the separate subject agrees. When the separate subject is missing, it keeps the decoded prefix. Synthetic raw MIME fixtures prefer usable plain text and use Unicode HTML text when the plain alternative is empty. The old decoded records cannot recover their original MIME alternatives.

The same components and split apply throughout. Two records join a component if a candidate formats them identically. A chain of such matches stays in one component across sources and labels. Of 56 records, 54 enter the common cohort with 40 connected components. One lacks the current body input and one exceeds the current token budget. The ten-message floor excludes the sparse folder. Ten filings with one input group leave another folder unsplittable. Three folders contribute 32 fitting and 11 held-out records.

| Input | Clipped records | Distinct inputs in the common cohort | Exact tokens for those inputs | Cold rebuild inputs on this fixture | Exact rebuild tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current body, 8,192 characters | 10 | 41 | 9,742 | 41 | 9,742 |
| Current structured, 8,192 characters | 10 | 42 | 10,407 | 43 | 10,422 |
| Subject and body, 8,192 characters | 10 | 41 | 9,684 | 42 | 9,687 |
| Subject and body, up to 8,192 tokens | 1 | 41 | 11,382 | 43 | 19,577 |
| Token cap plus sender | 1 | 41 | 11,598 | 43 | 19,793 |
| Token cap plus recipients | 1 | 41 | 11,598 | 43 | 19,793 |

Rebuild counts include all distinct valid fixture inputs for each candidate before cohort filtering. They assume an empty cache and eligibility to send those inputs. The estimated lower bound is three batches per candidate, with at most 20 inputs and a 64,000-token allowance per batch. These assumptions leave out packing losses, separate consent, outstanding claims, provider limits and cooldowns. The harness sends zero requests. The report lists the conservative token budget separately from exact token counts.

The local formatting and counting pass took about 1.86 seconds on one run with Python 3.13.18. Synthetic fit and evaluation took about 0.05–0.06 seconds per candidate. The timings include local work only.

The JSON report lists the exact fit and holdout IDs, per-folder counts, prediction errors and accepted decisions. It reports precision by predicted folder and coverage by true folder. It uses length bands of up to 1,024, 1,025–8,192 and over 8,192 characters in the stored body before clipping. The holdout has 2 short, 4 medium and 5 long records. The subject-and-body token proxy accepts 0, 2 and 2 of those records, respectively. It reports no precision for the short band because it accepts none.

## Compare vector sizes on fixed input

Use the subject-and-body token input unchanged for both dimensions. On this fixture, 41 distinct inputs in the common cohort require 503,808 vector bytes at 1,536 dimensions or 167,936 bytes at 512 dimensions. This is a two-thirds reduction in raw float64 vector storage. SQLite overhead and provider charges are outside this calculation.

The [published single-account experiment](architecture-decisions.md#evidence-from-the-pre-58-backup) shortened existing vectors and normalized them. It reported 86.43% accuracy at 512 dimensions and 86.63% at 1,536. That experiment used one input format and held-out sample. It cannot establish the quality of native 512-dimensional text-embedding-3-small output. The same published evidence found a small benefit from longer text in a local classifier. Separate address features in that sample did not test new headers inside an embedding.

## Decide before implementing a profile

Agree on the quality and cost criteria for input length, address fields and native vector dimension. Agree on the evaluation data and obtain explicit authorization before any provider comparison. Compare native dimensions on identical input and compare input variants at a fixed dimension on a shared holdout. Measure actual service latency and token use only if that evaluation is approved.

If a candidate proceeds, review its exact format, token limit, provider parameters and identity. Preserve the existing profile IDs and retained content. Keep preparation on the current verified cache and claims path. Verify that an interrupted or incomplete candidate fill cannot displace the active model or silently drop a viable destination. Publish the compatible model and selected profile together. The current draft leaves profile selection and runtime integration open.
