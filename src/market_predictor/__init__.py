from transformers import pipeline

MODEL_NAME = "facebook/bart-large-mnli"

def main() -> None:
    # Construct classifier
    classifier = pipeline(
        "zero-shot-classification", 
        MODEL_NAME, 
    )

    # Example posts
    posts = [
        "I am eating fruit.",
        "Windows has really gone downhill.",
        "Bored as hell.",
        "My HP printer is broken.",
        "Just got fired from Staples.",
        "What kind of bird is this?",
    ]

    # Filter each post based on whether it "is about a company" or "not about a company"
    filtered_posts = list(filter(
        lambda post: is_category(classifier, post, "is about a company", "not about a company"),
        posts))

    # Print the filtered posts
    print(filtered_posts)

def is_category(classifier: ZeroShotClassificationPipeline, post: str, accept: str, reject: str) -> bool:
    result = classifier(
        post,
        [ accept, reject ]
    )

    return result["labels"][0] == accept
