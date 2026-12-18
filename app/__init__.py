import os

# Must run before torch loads its OpenMP runtime: idle OpenMP threads otherwise spin-wait between batches and starve
# the request-decode threads on the same cores (ResNet-50 batched, 50 users: 17-22 req/s spinning, 26-28 passive).
# setdefault so a user can still override it.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
