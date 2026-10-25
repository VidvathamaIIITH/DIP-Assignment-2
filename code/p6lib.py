"""Load the function definitions of p6.py WITHOUT running its experiments (p6.py is a top-level
script). Used by p6_real.py. Module-level constants needed by those functions are re-created here."""
import ast
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

_HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    src = open(os.path.join(_HERE, 'p6.py'), encoding='utf-8').read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    ns = {'__name__': 'p6lib'}
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'p6.py', 'exec'), ns)
    r = json.load(open(os.path.join(C.OUT, 'P6', 'results.json')))
    fit = r['6.3']['fit_log10Kopt_vs_log10Kwhite']
    ns.update(D=C.out_dir('P6'), LUMA=np.array([0.299, 0.587, 0.114]), a_fit=fit['a'], b_fit=fit['b'], CROP=None)
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'figure.dpi': 110})
    return ns
