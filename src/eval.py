import numpy as np

def precision_at_k(pred, true, k=10):
    pred_k = set(pred[:k])
    true_set = set(true)
    return len(pred_k & true_set) / float(k)

def recall_at_k(pred, true, k=10):
    pred_k = set(pred[:k])
    true_set = set(true)
    return len(pred_k & true_set) / float(len(true_set))

def main():
    pred = [1,2,3,4,5,6]
    true = [3,4,7]

    print("Precision@5 =", precision_at_k(pred, true, k=5))
    print("Recall@5    =", recall_at_k(pred, true, k=5))

if __name__ == "__main__":
    main()
