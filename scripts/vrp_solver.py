
#!/usr/bin/env python3
# Heuristic VRP solver (Clarke-Wright Savings + 2-opt per route).
import argparse, pandas as pd, numpy as np, math
from itertools import combinations
from pathlib import Path

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2-lat1)
    dl = math.radians(lon2-lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dl/2)**2
    return R*2*math.atan2(math.sqrt(a), math.sqrt(1-a))

def cw_savings(depot, customers, capacity):
    routes = {i:[i] for i in range(len(customers))}
    n = len(customers)
    d0 = np.array([haversine(depot[0],depot[1],c[0],c[1]) for c in customers])
    dm = np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            if i<j:
                dm[i,j] = dm[j,i] = haversine(customers[i][0],customers[i][1],customers[j][0],customers[j][1])
    savings = []
    for i,j in combinations(range(n),2):
        s = d0[i] + d0[j] - dm[i,j]
        savings.append((s,i,j))
    savings.sort(reverse=True)
    route_of = {i:i for i in range(n)}
    load = {i: customers[i][2] for i in range(n)}
    for s,i,j in savings:
        ri, rj = route_of[i], route_of[j]
        if ri==rj: continue
        r_i = routes[ri]; r_j = routes[rj]
        if load[ri]+load[rj] > capacity:
            continue
        merged = None
        if r_i[-1]==i and r_j[0]==j:
            merged = r_i + r_j
        elif r_i[0]==i and r_j[-1]==j:
            merged = list(reversed(r_i)) + list(reversed(r_j))
        elif r_i[-1]==i and r_j[-1]==j:
            merged = r_i + list(reversed(r_j))
        elif r_i[0]==i and r_j[0]==j:
            merged = list(reversed(r_i)) + r_j
        if merged:
            routes[ri] = merged
            for k in routes[rj]:
                route_of[k] = ri
            load[ri] += load[rj]
            del routes[rj]; del load[rj]
    return list(routes.values())

def route_distance(route, depot, customers):
    dist = 0.0
    prev = depot
    for idx in route:
        c = customers[idx]
        dist += haversine(prev[0],prev[1],c[0],c[1])
        prev = c
    dist += haversine(prev[0],prev[1],depot[0],depot[1])
    return dist

def two_opt(route, depot, customers):
    best = route
    best_cost = route_distance(route, depot, customers)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best)-1):
            for j in range(i+1, len(best)):
                new = best[:i] + best[i:j][::-1] + best[j:]
                c = route_distance(new, depot, customers)
                if c + 1e-6 < best_cost:
                    best, best_cost = new, c
                    improved = True
                    break
            if improved: break
    return best

def main(args):
    stops = pd.read_csv(args.stops_csv)
    depot = (args.depot_lat, args.depot_lon)
    customers = list(zip(stops['lat'].values, stops['lon'].values, stops['demand'].values))
    routes = cw_savings(depot, customers, args.vehicle_capacity)
    routes = [two_opt(r, depot, customers) for r in routes]
    rows = []
    for ridx, r in enumerate(routes, start=1):
        for seq, idx in enumerate(r, start=1):
            rows.append({'route_id': ridx, 'seq': seq, 'customer_id': stops.iloc[idx]['customer_id'], 'lat': stops.iloc[idx]['lat'], 'lon': stops.iloc[idx]['lon']})
    out = pd.DataFrame(rows)
    Path('outputs').mkdir(exist_ok=True, parents=True)
    out.to_csv(args.output_csv, index=False)
    # summary
    tot_dist = sum(route_distance(r, depot, customers) for r in routes)
    with open(args.summary_txt, 'w') as f:
        f.write(f"Routes: {len(routes)}\nTotal distance (km): {tot_dist:.2f}\n")
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--stops_csv', default='data/stops.csv')
    parser.add_argument('--depot_lat', type=float, default=43.0389)
    parser.add_argument('--depot_lon', type=float, default=-87.9065)
    parser.add_argument('--vehicle_capacity', type=int, default=70)
    parser.add_argument('--output_csv', default='outputs/routes.csv')
    parser.add_argument('--summary_txt', default='outputs/summary.txt')
    args = parser.parse_args()
    main(args)
