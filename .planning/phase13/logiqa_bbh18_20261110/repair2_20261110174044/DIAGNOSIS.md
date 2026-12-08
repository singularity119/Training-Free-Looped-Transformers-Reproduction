# Repair2: bootstrap shared ancestor race

Previous repair task5052910/job4474753/contract21440317 FAILED at17:30:20.
2026-11-10 17:40 built-in browser contract read shows BOTH master-0 and worker-0
Error, unlike original task5051738 whose worker survives. OSS output prefix has0
objects: no new inference outputs to reuse from repair1.

Platform worker-0/process_0.log:
bootstrap.py line64: evidence.mkdir(parents=True, exist_ok=False)
FileNotFoundError for bootstrap/node-1, recursive parent creation then
FileExistsError: [Errno17] File exists: .../repair1_20261110171835/bootstrap.
Master error PeerDisconncted at17:36:22 is secondary to peer startup failure.

Earlier repair fixed only worker-group shared ancestry, missing bootstrap ancestry.
Repair2 makes node0 sole creator of bootstrap parent; node1 waits120s for visibility,
then each makes its own exclusive node directory with parents=False. No exceptions
are swallowed and no raw files overwritten. Existing single-writer group setup retained.
Node1-first two-thread local bootstrap test passed;3072 pairs unique and disjoint
from original surviving node assignments. Uploaded bootstrap/config/pairs reread equal.
Real Jindo startup remains to be verified after submission; no GPU preflight claim.
Models,18 recipes,prompts,tokens,precision,budget,batch,packing unchanged.
New16 plus original surviving8 stays within user's explicit temporary24 allowance.
