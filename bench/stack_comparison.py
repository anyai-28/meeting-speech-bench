"""同じ録音と条件がそろった候補を取得する。"""

def matched_baselines(subject, groups):
    keys = {(r["meeting"], r["condition"]) for r in subject}
    results = {}
    for name, rows in groups.items():
        index = {(r["meeting"], r["condition"]): r for r in rows}
        if keys and keys <= index.keys():
            results[name] = [index[key] for key in sorted(keys)]
    return results

