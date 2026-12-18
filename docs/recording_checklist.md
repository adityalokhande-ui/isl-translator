# Recording checklist (your team records; reviewers validate)

## Signs to record yourselves (not in INCLUDE)
HOW, WHERE, NAME, STAND, HELP, NEED, COME, FOOD, EAT, FINISH, UNDERSTAND, KNOW-NOT
(12 signs). Pointing words (THERE, MY, this/that) are detected by the spatial module, not recorded as classes.

## Targets for the MVP
- 3 signers x 30 clips per sign = 90 clips per sign (about 1,100 clips; roughly 40 minutes of raw footage).
- 1.5-2 s per clip, hands start and end at rest.
- Vary distance, lighting and background across takes; include both dominant hands if signers differ.
- Hold out one signer completely for testing (signer-independent split).

## File naming
`data/raw/<SIGN>/<signer>_<nn>.webm` (raw video stays private; only landmarks are used for training and are never committed).

## Validation (before you trust any accuracy number)
- Your team is probably not a set of native ISL signers. Ask a deaf-school educator or ISLRTC-certified
  interpreter to check each sign you record, and tick `verified_by_isl_signer` in `data/lexicon.json`.
- Ask a Chhattisgarhi language reviewer to fill and tick every `needs_reviewer` / `from_seed_unverified` entry.
- Keep signed feedback sheets and consent forms for the report. Keep reviewers' phone numbers and emails
  out of the public repo.

## ISL letters (separate pass)
26 letters x 3 signers x about 30 samples. Take the reference from the ISLRTC dictionary, not from AI-generated images.
