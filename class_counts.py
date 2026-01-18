# class_counts.py
import os
root="dataset"
counts={}
for label in os.listdir(root):
    p=os.path.join(root,label)
    if os.path.isdir(p):
        counts[label]=len([f for f in os.listdir(p) if f.lower().endswith(".wav")])
print("Counts per class:")
for k in sorted(counts):
    print(k, counts[k])

