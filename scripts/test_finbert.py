from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="ProsusAI/finbert"
)

result = classifier(
    "TCS announces strong quarterly earnings."
)
result1 = classifier(
    "Infosys reports losses."
)

print(result)
print(result1)