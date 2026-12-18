#!/usr/bin/env python3
"""Encoders for the dataset-to-dataset tests (17 Dec 2026): the same three recipes as b1, c1, c2, but pre-trained on the 508 unlabelled POPANE recordings ONLY.
No WESAD, Stress-Predict, AffectiveROAD, exam, SWELL or Campanella signal is used, so one set of encoders is clean for every pair.
  python zp_pretrain.py p1|p2|p3"""
import sys, types
import zs3, zs4
t = sys.argv[1]; zs3.SUBJECTS, zs4.SUBJECTS = [], []                         # drop WESAD from the pre-training list
a = types.SimpleNamespace(tag=t, epochs=25, dim=96, layers=3, ctx=24, wesad_only=False, threads=2, seed={"p1": 42, "p2": 42, "p3": 43}[t])
(zs3 if t == "p1" else zs4).pretrain(a)
