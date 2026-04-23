import os
import sys
import numpy as np
import requests

MOVIE_PLOTS = [
    "The Martian — An astronaut is stranded alone on Mars and must engineer his own survival using science and sheer grit until a rescue mission can reach him.",
    "Ocean's Eleven — A smooth-talking ex-con assembles a crew of eleven specialists to pull off a simultaneous heist of three Las Vegas casino vaults.",
    "The Notebook — A young couple falls passionately in love one summer, is torn apart by class and war, and finds each other decades later.",
    "Hereditary — After their secretive grandmother dies, a family begins to unravel dark ancestral secrets and a supernatural presence that haunts them.",
    "Inception — A thief who steals corporate secrets through dream-sharing technology is offered a chance to have his criminal history erased if he plants an idea in a target's subconscious.",
    "March of the Penguins — A documentary following the yearly journey of emperor penguins across Antarctica as they march, mate, and protect their young against brutal conditions.",
    "The Fast and the Furious — An undercover cop infiltrates a crew of Los Angeles street racers suspected of pulling off high-speed truck hijackings.",
    "Her — A lonely writer in near-future Los Angeles develops a deep romantic relationship with an advanced artificial intelligence operating system.",
]

QUERY = "a heist in space"


# --- OpenAI version (commented — kept for reference) ---
# from openai import OpenAI
#
# def embed(client, texts, dimensions):
#     response = client.embeddings.create(
#         model="text-embedding-3-small",
#         input=texts,
#         dimensions=dimensions,
#     )
#     return np.array([item.embedding for item in response.data])


# --- Jina version (active) ---
def embed(texts, dimensions):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={
            "model": "jina-embeddings-v3",
            "input": texts,
            "dimensions": dimensions,
        },
        timeout=30,
    )
    response.raise_for_status()
    return np.array([item["embedding"] for item in response.json()["data"]])


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def rank(query_vec, plot_vecs):
    scores = [cosine_sim(query_vec, v) for v in plot_vecs]
    order = np.argsort(scores)[::-1]
    return [(i, scores[i]) for i in order]


def print_ranked(title, ranked):
    print(f"\n=== {title} ===")
    for place, (i, score) in enumerate(ranked, start=1):
        print(f"{place}. [score: {score:.3f}] {MOVIE_PLOTS[i]}")


def main():
    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    print(f'Query: "{QUERY}"')

    vecs_1024 = embed([QUERY] + MOVIE_PLOTS, dimensions=1024)
    ranked_1024 = rank(vecs_1024[0], vecs_1024[1:])
    print_ranked("Ranked with 1024 dims (full)", ranked_1024)

    vecs_512 = embed([QUERY] + MOVIE_PLOTS, dimensions=512)
    ranked_512 = rank(vecs_512[0], vecs_512[1:])
    print_ranked("Ranked with 512 dims (Matryoshka truncated)", ranked_512)

    print(
        "\nNotice that the top-3 results are usually the same — "
        "truncating to 512 dims cut embedding size by 2x with minimal ranking change."
    )


if __name__ == "__main__":
    main()
