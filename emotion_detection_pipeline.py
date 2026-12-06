import re
from datasets import load_dataset

EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def load_dair_emotion_splits(config_name="split"):
    ds = load_dataset("dair-ai/emotion", config_name)
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    label_names = ds["train"].features["label"].names
    train_df["emotion"] = train_df["label"].map(lambda i: label_names[i])
    test_df["emotion"] = test_df["label"].map(lambda i: label_names[i])
    return train_df, test_df


class TweetPreprocessor:
    def clean_tweet(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#", "", text)
        text = re.sub(r"[^a-z\s']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text


class EmotionLexiconAnalyzer:
    def __init__(self):
        self.lexicon = {
            "sadness": {
                "sad", "unhappy", "depressed", "lonely", "heartbroken", "cry",
                "crying", "grief", "miserable", "hopeless", "disappointed",
                "hurt", "sorrow", "gloomy", "down", "miss", "missing", "pain",
                "tragic", "regret", "guilty", "ashamed", "tired", "exhausted"
            },
            "joy": {
                "happy", "joy", "joyful", "excited", "glad", "wonderful",
                "amazing", "great", "awesome", "fantastic", "delighted",
                "cheerful", "smile", "smiling", "laugh", "fun", "enjoy",
                "blessed", "grateful", "thankful", "proud", "elated", "thrilled"
            },
            "love": {
                "love", "loving", "loved", "adore", "caring", "affection",
                "sweet", "darling", "honey", "beloved", "romantic", "passion",
                "devoted", "fond", "cherish", "kind", "warmth", "supportive",
                "soulmate", "kiss", "hug", "heart"
            },
            "anger": {
                "angry", "mad", "furious", "annoyed", "irritated", "hate",
                "hating", "rage", "outraged", "frustrated", "pissed", "bitter",
                "resent", "hostile", "disgusted", "offended", "jealous",
                "envious", "rude", "stupid", "idiotic", "awful"
            },
            "fear": {
                "afraid", "scared", "terrified", "anxious", "anxiety", "nervous",
                "worried", "worry", "fear", "fearful", "panic", "panicking",
                "frightened", "horror", "dread", "insecure", "stressed",
                "overwhelmed", "helpless", "vulnerable", "paranoid", "threat"
            },
            "surprise": {
                "surprised", "surprise", "shocked", "shocking", "amazed",
                "astonished", "stunned", "unexpected", "unbelievable", "wow",
                "whoa", "sudden", "suddenly", "weird", "strange", "curious",
                "speechless", "startled"
            }
        }

    def score_lexicon(self, cleaned_text: str) -> dict:
        tokens = cleaned_text.split()
        total_tokens = max(len(tokens), 1)
        scores = {}
        for emotion in EMOTION_LABELS:
            vocab = self.lexicon.get(emotion, set())
            matches = sum(1 for tok in tokens if tok in vocab)
            scores[emotion] = matches / total_tokens
        return scores
