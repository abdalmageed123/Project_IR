
from sklearn.feature_extraction.text import TfidfVectorizer

def build_vectorizer(documents):
    """
    documents: dict {doc_id: text}
    """

    doc_ids = list(documents.keys())
    texts = list(documents.values())

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=100000
    )

    doc_vectors = vectorizer.fit_transform(texts)

    return vectorizer, doc_vectors, doc_ids
