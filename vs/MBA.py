import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import warnings
import os

warnings.filterwarnings('ignore')

def load_data(file_path):
    df = pd.read_csv(file_path)
    df["TransactionID"] = df["Member_number"].astype(str) + "_" + df["Date"].astype(str)
    return df

def preprocess(df):
    basket = (
        df.groupby(["TransactionID", "itemDescription"])["itemDescription"]
        .count()
        .unstack()
        .fillna(0)
        .applymap(lambda x: 1 if x > 0 else 0)
    )
    return basket

def generate_frequent_itemsets(basket, min_support=0.001, method='apriori'):
    if method == 'apriori':
        frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    elif method == 'fpgrowth':
        frequent_itemsets = fpgrowth(basket, min_support=min_support, use_colnames=True)
    else:
        raise ValueError("Method must be 'apriori' or 'fpgrowth'")
    return frequent_itemsets

def generate_rules(frequent_itemsets, min_confidence=0.05):
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    return rules

def save_rules(rules, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rules.to_csv(output_path, index=False)
    print(f"Rules saved to {output_path}")

def plot_top_itemsets(frequent_itemsets, top_n=10):
    top_itemsets = frequent_itemsets.sort_values("support", ascending=False).head(top_n)
    plt.figure(figsize=(10,6))
    plt.bar([str(i) for i in top_itemsets['itemsets']], top_itemsets['support'])
    plt.xticks(rotation=45, ha="right")
    plt.title(f"Top {top_n} Frequent Itemsets")
    plt.ylabel("Support")
    plt.show()

def plot_rules_network(rules_df, top_n=20):
    if rules_df.empty:
        print("No rules to plot.")
        return
    
    # Pick top rules by lift
    top_rules = rules_df.sort_values("lift", ascending=False).head(top_n)
    
    # Build graph
    G = nx.DiGraph()
    for _, row in top_rules.iterrows():
        lhs = ', '.join(list(row['antecedents']))
        rhs = ', '.join(list(row['consequents']))
        G.add_edge(lhs, rhs, weight=row['lift'])
    
    # Draw graph
    plt.close("all")
    fig, ax = plt.subplots(figsize=(12,8))
    pos = nx.spring_layout(G, k=1, seed=42)
    nx.draw(G, pos, ax=ax, with_labels=True, node_size=2500, node_color="lightblue",
            font_size=10, font_weight="bold", arrows=True)
    
    # Edge labels = lift
    edge_labels = nx.get_edge_attributes(G, 'weight')
    edge_labels = {k: f"{v:.2f}" for k, v in edge_labels.items()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax)
    
    plt.title(f"Association Rules Network Graph (Top {top_n} by Lift)", fontsize=14)
    plt.show()

def main():
    # Load data
    df = load_data("../data/mba.csv")

    # Preprocess
    basket = preprocess(df)

    # Generate frequent itemsets
    frequent_itemsets = generate_frequent_itemsets(basket, min_support=0.001)

    # Generate association rules
    rules = generate_rules(frequent_itemsets, min_confidence=0.05)
    print(f"Generated {len(rules)} rules")

    # Save rules
    save_rules(rules, "../outputs/rules.csv")

    # Plot top itemsets
    plot_top_itemsets(frequent_itemsets, top_n=10)

    # Plot network graph of top rules
    plot_rules_network(rules, top_n=20)

if __name__ == "__main__":
    main()
