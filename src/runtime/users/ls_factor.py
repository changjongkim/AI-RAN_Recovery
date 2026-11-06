#!/usr/bin/env python3
"""The factor that turns the received pilot REs into the channel estimate the neural receiver was trained with, for the
real-time runs with 3-4 users (N35).

The slot runtime (mu_radio.MuNrxPath, "fast" mode) forms the estimate as picked * factor, with picked the received
samples at each user's pilot REs (pilot, user, DMRS symbol, antenna) and one complex factor per (DMRS symbol, pilot,
user) taken once from the pyAerial LS estimator.  With two users on ports 0 and 2 (two CDM groups) that equals the
NVlabs estimate y/p.  With 3-4 users, two users share a CDM group through the frequency OCC, where the pyAerial
estimator despreads the OCC but the NVlabs code (sionna.ofdm.LSChannelEstimator, no interpolation) keeps y/p per RE.
This script takes the factor from the NVlabs estimate itself (``hhat`` of src/runtime/users/gen_users.py): a least
squares fit over the antennas on one slot, then checks it on every other slot of the file.
usage: python3 ls_factor.py SLOTS.npz OUT.npy        (prints the relative error on the other slots)
"""
import json
import sys

import numpy as np

data = np.load(sys.argv[1])
meta = json.loads(str(data["meta"]))
rx, hhat = data["rx"], data["hhat"]                                  # (slot, sc, symbol, ant), (slot, pilot, user, ant)
users, prbs = int(meta["num_tx"]), int(meta["prbs"])
sub = np.asarray(meta["dmrs_subcarrier_pos"])[:users]
pilot_sc = np.stack([np.concatenate([12 * p + sub[u] for p in range(prbs)]) for u in range(users)], axis=1)
dmrs = sorted(set(np.asarray(meta["dmrs_ofdm_pos"]).reshape(-1).tolist()))


def picked(slot):                                                    # (symbol, pilot, user, ant), as MuNrxPath
    p = np.take(rx[slot][pilot_sc], dmrs, axis=2)                    # (pilot, user, symbol, ant)
    return np.transpose(p, (2, 0, 1, 3))


def target(slot):
    return hhat[slot].reshape(len(dmrs), -1, users, hhat.shape[-1])


y, h = picked(0), target(0)
factor = (h * np.conj(y)).sum(axis=3, keepdims=True) / (np.abs(y) ** 2).sum(axis=3, keepdims=True)
errors = [float(np.linalg.norm(picked(s) * factor - target(s)) / np.linalg.norm(target(s))) for s in range(1, rx.shape[0])]
print(f"users {users}  slots checked {len(errors)}  relative error max {max(errors):.2e}  "
      f"|factor| min {np.abs(factor).min():.4f} max {np.abs(factor).max():.4f}")
assert max(errors) < 1e-3, "the factor does not reproduce the NVlabs estimate"
np.save(sys.argv[2], factor.astype(np.complex64))
