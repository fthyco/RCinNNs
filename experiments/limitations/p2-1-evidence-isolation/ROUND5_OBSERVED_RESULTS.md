# Development-only observed results
18/18 factorial terminal outcomes, 12 jointly feasible. Four reused raw checkpoints in V4, 14 new observed numerical summaries whose raw files are unavailable at final collection.
Joint KL rows N=128,2048,8192; columns s=128,2048,8192:
m1: [39.72,77.68,118.07];[44.79,83.31,113.72];[42.88,85.54,107.18] (all feasible).
m4: [252.00,594.97,1425.35];[376.51,1145.84,932.75];[452.38,783.69,819.81] (feasible only N128/s8192, N2048/s8192, N8192/s2048).
m1 fixed N=s2048 quality arms representative/redundant/undercovered/informative KL 83.31/89.14/54.01/119.81, population NLL .01879/.01865/.11826/.00921. Class counts matched; boundary selection induces covariate shift.
Equal passes 31.25: N128/2048/8192 steps125/2000/8000; KL53.28/106.34/85.54; population .42105/.03279/.01836. Target work proxy 100M: KL75.74/105.79/96.84; population .03337/.03179/.02731; last overshoot 7.94%. Not equal measured FLOPs. Sequential fixed reference reported complete but raw stage results unavailable; other sequential arms not verified. No claim of independent replication. Preserve new observations separately from V4 raw evidence; rerun missing raw artifacts before research use.
