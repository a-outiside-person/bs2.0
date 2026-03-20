import sys, traceback
sys.path.insert(0, 'c:/Users/21444/Desktop/code/bs2.0/src/strategies/TF_hs300')
from data_loader import build_dataloaders
try:
    build_dataloaders(verbose=True)
except Exception as e:
    with open('err.out', 'w', encoding='utf-8') as f:
        traceback.print_exc(file=f)
    print("Saved to err.out")
