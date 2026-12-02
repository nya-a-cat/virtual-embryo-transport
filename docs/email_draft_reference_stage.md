To: virtual.embryo.moonshot@gmail.com
Subject: Virtual Embryo Challenge - question: reference stage and external data on the P3 test boards (team Composition)

Dear organisers,

We are team Composition (Human Team track). Before we spend any P3 attempts we would like to confirm two
points about the test boards, so that we do not have to infer them.

1. Reference stage for DES / DCS on the test boards. The evaluation page says the change is measured
   against "the preceding stage". For the P3 test boards, is the reference:
   - T1:test (E12.5): E10.5 (the validation stage, now released) or E9.5 (the last original training stage)?
   - T2:heart:test_extrap (E12.5): E10.5 or E9.5?
   - T2:embryo:test_interp (E7.75): E7.5 or E7.25?
   And is the copy_last floor on each test board the same stage as that reference?

2. External data. For T1 and the T2 heart extrapolation we use the UCSC Cell Browser dataset "Mouse
   Developing Heart" (cells.ucsc.edu/?ds=mouse-dev-heart, CD1 and C57BL/6 wild type). At ingest we remove
   every cell staged after E9.5 up to and including E13.5, and we keep E9.5 and E14.5 onwards. We use only
   the expression counts and the stage labels (not the authors' cell-type labels, clusterings or
   embeddings, which were computed with the protected stages included). Is this use acceptable?

Thank you,
neko (captain), team Composition
