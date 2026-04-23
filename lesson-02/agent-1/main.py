import os
import sys
import chromadb
import numpy as np
import requests

ANIMALS = [
    # --- Mammals ---
    {"id": "m1", "category": "mammal", "habitat": "land",
     "text": "Cheetah — the fastest land animal, built for short sprints across African savannas, capable of reaching 70 mph in three seconds."},
    {"id": "m2", "category": "mammal", "habitat": "land",
     "text": "Grizzly bear — a massive omnivore of North American forests, feared for its strength, known to fish salmon from rivers by paw."},
    {"id": "m3", "category": "mammal", "habitat": "water",
     "text": "Blue whale — the largest animal ever to have lived, feeds almost entirely on tiny krill in deep ocean waters, and can weigh 200 tons."},
    {"id": "m4", "category": "mammal", "habitat": "water",
     "text": "Bottlenose dolphin — a highly intelligent marine mammal that hunts in coordinated pods and communicates through complex clicks and whistles."},
    {"id": "m5", "category": "mammal", "habitat": "air",
     "text": "Vampire bat — a small nocturnal mammal of Central America, the only mammal to feed exclusively on blood, navigating the night by echolocation."},
    {"id": "m6", "category": "mammal", "habitat": "air",
     "text": "Flying fox — the largest bat in the world, with a wingspan nearing five feet, glides between tropical fruit trees across Southeast Asia."},

    # --- Birds ---
    {"id": "b1", "category": "bird", "habitat": "air",
     "text": "Peregrine falcon — the fastest diving bird on Earth, reaches 240 mph in a hunting stoop, striking prey mid-air with lethal force."},
    {"id": "b2", "category": "bird", "habitat": "air",
     "text": "Bald eagle — a powerful raptor of North America with a seven-foot wingspan, known for snatching fish directly from lake surfaces."},
    {"id": "b3", "category": "bird", "habitat": "air",
     "text": "Hummingbird — tiny iridescent flyer whose wings beat 80 times per second, the only bird capable of true backward flight."},
    {"id": "b4", "category": "bird", "habitat": "land",
     "text": "Ostrich — the largest living bird, flightless but capable of running 45 mph across African plains on powerful two-toed feet."},
    {"id": "b5", "category": "bird", "habitat": "land",
     "text": "Emperor penguin — a flightless Antarctic bird that endures the coldest winter on Earth while incubating a single egg on its feet."},
    {"id": "b6", "category": "bird", "habitat": "water",
     "text": "Mallard duck — a widespread dabbling waterfowl that tips its body forward to feed on aquatic plants in shallow ponds and lakes."},

    # --- Reptiles ---
    {"id": "r1", "category": "reptile", "habitat": "land",
     "text": "Komodo dragon — apex predator of a handful of Indonesian islands, grows to ten feet long and delivers a venomous, bacteria-laced bite."},
    {"id": "r2", "category": "reptile", "habitat": "land",
     "text": "King cobra — the world's longest venomous snake, able to rear up a third of its body and 'growl' when threatened."},
    {"id": "r3", "category": "reptile", "habitat": "land",
     "text": "Chameleon — a slow-moving arboreal lizard famous for shifting skin color to signal mood and for its ballistic, telescoping tongue."},
    {"id": "r4", "category": "reptile", "habitat": "water",
     "text": "Saltwater crocodile — the largest living reptile, an ambush predator of tropical estuaries capable of explosive, fatal strikes."},
    {"id": "r5", "category": "reptile", "habitat": "water",
     "text": "Leatherback sea turtle — a deep-diving ocean turtle that hunts jellyfish and can migrate across entire oceans in a single year."},
    {"id": "r6", "category": "reptile", "habitat": "water",
     "text": "Green iguana — a large herbivorous lizard of Central American rainforests that dives from riverside branches to escape predators."},

    # --- Insects ---
    {"id": "i1", "category": "insect", "habitat": "air",
     "text": "Monarch butterfly — a vivid orange migrator that travels up to 3,000 miles from Canada to Mexico across multiple generations."},
    {"id": "i2", "category": "insect", "habitat": "air",
     "text": "Honeybee — a social insect whose colonies pollinate a third of the world's food crops and communicate flower locations by dance."},
    {"id": "i3", "category": "insect", "habitat": "air",
     "text": "Dragonfly — an ancient aerial predator with 360-degree vision, capable of hovering, flying backward, and catching prey mid-flight."},
    {"id": "i4", "category": "insect", "habitat": "land",
     "text": "Leafcutter ant — a tireless forager that slices leaf fragments many times its body weight and farms underground fungus for food."},
    {"id": "i5", "category": "insect", "habitat": "land",
     "text": "Stag beetle — a large forest-floor insect whose males wield enormous antler-like mandibles to wrestle rivals for mates."},
    {"id": "i6", "category": "insect", "habitat": "water",
     "text": "Water strider — a lightweight insect that walks on the surface tension of ponds, hunting smaller insects that fall into the water."},

    # --- Fish ---
    {"id": "f1", "category": "fish", "habitat": "water",
     "text": "Great white shark — a massive ocean predator with serrated teeth that detects prey by faint electrical signals in the water."},
    {"id": "f2", "category": "fish", "habitat": "water",
     "text": "Whale shark — the largest fish alive, a gentle filter-feeder that cruises warm tropical seas straining plankton from the water."},
    {"id": "f3", "category": "fish", "habitat": "water",
     "text": "Clownfish — a small coral-reef fish immune to anemone stings, living in a mutualistic partnership that protects it from predators."},
    {"id": "f4", "category": "fish", "habitat": "water",
     "text": "Electric eel — a South American river fish that generates 600-volt shocks to stun prey and ward off caimans."},
    {"id": "f5", "category": "fish", "habitat": "water",
     "text": "Atlantic salmon — an iconic migratory fish that swims hundreds of miles upstream, leaping waterfalls to spawn where it was born."},
    {"id": "f6", "category": "fish", "habitat": "water",
     "text": "Anglerfish — a deep-sea ambush predator that dangles a bioluminescent lure above its fanged mouth to attract curious prey."},
]


def embed_texts(texts, dimensions=512):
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


def ingest_animals(collection, animals):
    print(f"Fresh collection — embedding + adding {len(animals)} animals...")
    vectors = embed_texts([a["text"] for a in animals])
    collection.add(
        ids=[a["id"] for a in animals],
        documents=[a["text"] for a in animals],
        embeddings=vectors.tolist(),
        metadatas=[{"category": a["category"], "habitat": a["habitat"]} for a in animals],
    )


def query_with_filter(collection, text, where=None, top_k=3):
    query_vec = embed_texts([text])[0].tolist()
    return collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        where=where,
    )


def print_results(title, results):
    print(f"\n=== {title} ===")
    ids = results["ids"][0]
    docs = results["documents"][0]
    dists = results["distances"][0]
    metas = results["metadatas"][0]
    for place, (rid, doc, dist, meta) in enumerate(zip(ids, docs, dists, metas), start=1):
        print(f"{place}. [{rid}] distance={dist:.3f}  ({meta['category']}/{meta['habitat']})")
        print(f"     {doc}")


def main():
    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    client = chromadb.PersistentClient(path="./chroma_data")
    collection = client.get_or_create_collection(
        "animals",
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        ingest_animals(collection, ANIMALS)
    else:
        print(f"Loaded existing collection with {collection.count()} documents — skipping ingestion.")

    # Query 1 — no filter. "Fastest predator" should surface cheetah + peregrine.
    r1 = query_with_filter(collection, "the fastest predator")
    print_results('Q1: "the fastest predator" (no filter)', r1)

    # Query 2 — same query, mammals only. Falcon drops out; cheetah stays on top.
    # Try changing category to 'bird' and rerun — the falcon should take #1.
    r2 = query_with_filter(collection, "the fastest predator", where={"category": "mammal"})
    print_results('Q2: "the fastest predator" WHERE category=mammal', r2)

    # Query 3 — an airborne animal. Birds and the vampire bat should rank high.
    r3 = query_with_filter(collection, "an animal that can fly", where={"habitat": "air"})
    print_results('Q3: "an animal that can fly" WHERE habitat=air', r3)

    # Query 4 — compound filter. Largest creatures that live in water and are
    # either mammals or fish — blue whale, whale shark, dolphin territory.
    r4 = query_with_filter(
        collection,
        "largest animal",
        where={"$and": [{"category": {"$in": ["mammal", "fish"]}}, {"habitat": "water"}]},
    )
    print_results('Q4: "largest animal" WHERE (mammal OR fish) AND habitat=water', r4)


if __name__ == "__main__":
    main()
