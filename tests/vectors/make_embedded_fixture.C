// Write embedded_basket.root (run once; the file is committed): a tree `Events` of 100 entries whose baskets are so
// small that ROOT writes several of each branch to the file and keeps the last, still in memory at close, in the
// branch record (uproot calls these embedded baskets): a scalar `x/F`, a count `n/I`, a counted `pt[n]/F`, a fixed
// array `xyz[3]/D` (whose last basket fills up and goes to the file) and an unsplit `std::vector<int>` `ids`. Each
// value is a simple function of its entry and place, which tests/bulk.rs checks.
//
// With any ROOT 6 (6.38.04 wrote the committed file):
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_embedded_fixture.C
//   mv embedded_basket.root <repo>/tests/vectors/
#include <vector>
#include "TFile.h"
#include "TTree.h"

void make_embedded_fixture() {
  TFile f("embedded_basket.root", "RECREATE");
  TTree *t = new TTree("Events", "the last basket of each branch kept in the tree record");
  t->SetAutoFlush(0);
  float x;
  int n;
  float pt[3];
  double xyz[3];
  std::vector<int> ids;
  t->Branch("x", &x, "x/F", 128);
  t->Branch("n", &n, "n/I", 128);
  t->Branch("pt", pt, "pt[n]/F", 128);
  t->Branch("xyz", xyz, "xyz[3]/D", 128);
  t->Branch("ids", &ids, 128);
  for (int e = 0; e < 100; ++e) {
    x = 0.5f * e;
    n = e % 4 == 3 ? 0 : e % 4;
    for (int i = 0; i < n; ++i) pt[i] = e + 0.25f * i;
    xyz[0] = e;
    xyz[1] = -e;
    xyz[2] = 0.5 * e;
    ids.clear();
    for (int i = 0; i < e % 3; ++i) ids.push_back(10 * e + i);
    t->Fill();
  }
  // TTree::Write flushes every basket to the file first; streaming the tree as it is keeps the last ones in it.
  f.WriteTObject(t);
  f.Close();
}
