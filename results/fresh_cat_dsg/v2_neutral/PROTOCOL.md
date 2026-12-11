# fresh_cat DSG v2 (category-neutral) — protocol note, written 2026-12-11 ~01:47Z BEFORE any v2 answer was seen
Change made AFTER seeing v1 results (Ivan's request), applied identically to all three arms (SFT, LD-72, GT):
"piece of furniture" -> "object" in the question-generator prompt and the judge prompt (dsg/neutral/), and Q1 is forced to
"Is this a <ShapeNet category name>?" (root; other questions keep their generated dependencies). Nothing else changed
(same views, judges, seeds, stats). v1 (original pipeline) is kept in ../ and both are reported.
