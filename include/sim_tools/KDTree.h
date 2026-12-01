#ifndef KDTREE_H
#define KDTREE_H
#include "GroundStiffness.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>

/*
// GroundStiffness struct with x, y coordinates and stiffness value
struct GroundStiffness {
    double x;
    double y;
    double stiffness;
};
*/
struct Node {
    GroundStiffness data;
    Node* left;
    Node* right;
    int axis;

    Node(GroundStiffness gs, int ax) : data(gs), left(nullptr), right(nullptr), axis(ax) {}
};

class KDTree {
public:
    KDTree();

    void insert(const GroundStiffness& gs);
    /// Build a balanced tree from all points at once (median splits).
    /// Use this instead of repeated insert() for sorted input such as grid CSVs,
    /// which otherwise produce a degenerate, list-like tree.
    void build(std::vector<GroundStiffness> points);
    GroundStiffness nearestNeighbor(const GroundStiffness& target);

private:
    Node* root;

    Node* insertRec(Node* node, const GroundStiffness& gs, int depth);
    Node* buildRec(std::vector<GroundStiffness>& pts, size_t begin, size_t end, int depth);
    double distanceSquared(const GroundStiffness& a, const GroundStiffness& b);
    GroundStiffness nearestRec(Node* node, const GroundStiffness& target, GroundStiffness best, double bestDist);
};

#endif // KDTREE_H
