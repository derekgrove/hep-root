// Write the ROOT-made ntuple fixtures of tests/ntuples.rs (run once; the files are committed):
//
//   stl_vectors.root   TDirectory `ntuple` with tree `Events` (6 entries): unsplit std::vector branches of every basic
//                      type (entry 0 has every vector empty), a nested vector, a string and a vector of strings (not
//                      readable), scalars, a fixed array `pv[3]/F` and a jagged `c_pt[nC]/F`.
//   split_clones.root  tree `t` (3 entries): a split TClonesArray of TLorentzVector `mus` (member branches such as
//                      `mus.fE`, one value per element; `mus.fP` is a TVector3 object, not read) and a
//                      std::vector<TLorentzVector> `jets`, which ROOT 6.38 writes unsplit (TVector3's custom streamer)
//                      and the reader refuses.
//
// With any ROOT 6 (6.38.04 wrote the committed files, so their vectors carry header version 10):
//
//   cd <scratch dir> && root -l -b -q <repo>/crates/cms-root/tests/vectors/make_root_fixtures.C
//   mv stl_vectors.root split_clones.root <repo>/crates/cms-root/tests/vectors/
//
// GenerateDictionary leaves AutoDict_* files in the working directory, hence the scratch dir. The values the tests
// expect are printed by make_ntuple_fixtures.py (read back with uproot).
#include <string>
#include <vector>
#include "TClonesArray.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TInterpreter.h"
#include "TLorentzVector.h"
#include "TTree.h"

void stl_vectors() {
  TFile f("stl_vectors.root", "RECREATE");
  TDirectory *d = f.mkdir("ntuple");
  d->cd();
  TTree t("Events", "std::vector branches");
  std::vector<float> jet_pt;
  std::vector<double> jet_eta;
  std::vector<int> mu_charge;
  std::vector<bool> mu_tight;
  std::vector<unsigned int> hits;
  std::vector<short> s16;
  std::vector<unsigned short> u16;
  std::vector<long long> i64;
  std::vector<ULong64_t> u64;
  std::vector<long> lng;
  std::vector<char> i8;
  std::vector<unsigned char> u8;
  std::vector<std::vector<float>> jet_const;
  std::string label;
  std::vector<std::string> tags;
  unsigned int run = 316877;
  ULong64_t evt = 0;
  float pv[3] = {0.25f, -0.5f, 1.5f};
  int nC = 0;
  float c_pt[4];
  t.Branch("jet_pt", &jet_pt);
  t.Branch("jet_eta", &jet_eta);
  t.Branch("mu_charge", &mu_charge);
  t.Branch("mu_tight", &mu_tight);
  t.Branch("hits", &hits);
  t.Branch("s16", &s16);
  t.Branch("u16", &u16);
  t.Branch("i64", &i64);
  t.Branch("u64", &u64);
  t.Branch("lng", &lng);
  t.Branch("i8", &i8);
  t.Branch("u8", &u8);
  t.Branch("jet_const", &jet_const);
  t.Branch("label", &label);
  t.Branch("tags", &tags);
  t.Branch("run", &run, "run/i");
  t.Branch("evt", &evt, "evt/l");
  t.Branch("pv", pv, "pv[3]/F");
  t.Branch("nC", &nC, "nC/I");
  t.Branch("c_pt", c_pt, "c_pt[nC]/F");
  for (int i = 0; i < 6; ++i) {
    jet_pt.clear(); jet_eta.clear(); mu_charge.clear(); mu_tight.clear(); hits.clear(); s16.clear(); u16.clear();
    i64.clear(); u64.clear(); lng.clear(); i8.clear(); u8.clear(); jet_const.clear(); tags.clear();
    if (i > 0) {
      for (int j = 0; j < i % 4; ++j) {
        jet_pt.push_back(30.5f + j);
        jet_eta.push_back(-1.25 + 0.5 * j);
        jet_const.push_back(std::vector<float>(j + 1, 1.f));
      }
      mu_charge.push_back(-1);
      if (i % 2) mu_charge.push_back(1);
      mu_tight.push_back(i % 3 == 0);
      mu_tight.push_back(true);
      hits.push_back(4000000000u + i);
      s16.push_back(-300 - i); s16.push_back(7);
      u16.push_back(65000 + i);
      i64.push_back(-5000000000LL - i);
      u64.push_back((1ULL << 40) + i);
      lng.push_back(-7000000000L + i);
      i8.push_back(-5); i8.push_back('A');
      u8.push_back(200); u8.push_back(i);
      tags.push_back(i % 2 ? "odd" : "even");
    }
    label = i % 2 ? "odd" : "even";
    evt = 1000 + i;
    nC = i % 3;
    for (int k = 0; k < nC; ++k) c_pt[k] = 5.5f + k;
    t.Fill();
  }
  t.Write();
  f.Close();
}

void split_clones() {
  TFile f("split_clones.root", "RECREATE");
  TTree t("t", "split TLorentzVector collections");
  std::vector<TLorentzVector> jets;
  TClonesArray *mus = new TClonesArray("TLorentzVector");
  t.Branch("jets", &jets, 32000, 99);
  t.Branch("mus", &mus, 32000, 99);
  for (int i = 0; i < 3; ++i) {
    jets.clear();
    mus->Clear();
    for (int j = 0; j <= i; ++j) {
      TLorentzVector v;
      v.SetPxPyPzE(1.5 * (j + 1), -0.5 * i, 2.0 + j, 10.0 * (j + 1) + i);
      jets.push_back(v);
      new ((*mus)[j]) TLorentzVector(v);
    }
    t.Fill();
  }
  t.Write();
  f.Close();
}

void make_root_fixtures() {
  gInterpreter->GenerateDictionary("vector<vector<float> >", "vector");
  gInterpreter->GenerateDictionary("vector<TLorentzVector>", "vector;TLorentzVector.h");
  stl_vectors();
  split_clones();
}
