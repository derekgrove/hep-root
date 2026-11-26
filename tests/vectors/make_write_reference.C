// Write write_reference.root, ROOT's own file of the content tests/write.rs writes with hep_root::write, so that
// test can compare the two object by object (run once; the file is committed):
//
//   limit                 TTree, Combine's limit tree: 3 entries of 10 branches (D, I and F)
//   types                 TTree, 3 entries of one branch per leaf type (O B b S s I i L l F D)
//   empty                 TTree, one D branch, no entries
//   th1f                  TH1F, 2 bins on [0, 2], fSumw2, statistics from TH1::ResetStats
//   th1f_plain            TH1F, 3 bins on [-1, 2], no fSumw2, an overflow content
//   th1d_var              TH1D, variable edges 0, 1, 3, 6, axis titles, no fSumw2, a NaN underflow and an infinite
//                         overflow, fEntries set to 42 after ResetStats
//   shapes_fit_b/A/total  TH1F as cardfit writes Combine's shapes: name = title, bins on [0, n], fSumw2
//   shapes_fit_b/A/th1d   TH1D, 2 bins on [0, 1], fSumw2, underflow and overflow cells, a negative bin
//   labels/all            TH1D, every bin labelled (the axis turns alphanumeric and extendable), fSumw2
//   labels/some           TH1F, two of four bins labelled, in the order 3, 1
//   labels/both           TH2D, x fully labelled, y labelled on two of three bins (two lists of labels in one record)
//   th2f                  TH2F, 3 x 2 bins, fSumw2, flow cells, titles on all three axes
//   th2d_var              TH2D, variable x edges, no fSumw2, a negative cell, fEntries set to 17
//   th3f                  TH3F, 2 x 2 x 2 bins, fSumw2, flow cells, titles on all three axes
//   th3d_var              TH3D, variable edges on every axis, no fSumw2, a label on z
//   kinds/th{1,2,3}{c,s,i,l}  every integer kind in every dimension, at the extremes of its type
//   graphs/g              TGraph of 3 points
//   graphs/none           TGraph of no points
//   graphs/ge             TGraphErrors of 3 points
//   graphs/gae            TGraphAsymmErrors of 3 points, with a minimum and a maximum set
//   profiles/p            TProfile, 3 bins, unweighted fills in every cell, statistics from TH1::ResetStats
//   profiles/p_s          TProfile, error option "s", weighted fills (fBinSumw2), variable bins, ResetStats
//   profiles/p2           TProfile2D, 2 x 2 bins, weighted fills, ResetStats
//
// Uncompressed (compression setting 0), as hep_root::write writes by default. With any ROOT 6 (6.38.04 wrote the
// committed file):
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_write_reference.C
//   mv write_reference.root <repo>/tests/vectors/
#include <cmath>
#include <limits>

#include "TDirectory.h"
#include "TFile.h"
#include "TGraphAsymmErrors.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "TH2.h"
#include "TH3.h"
#include "TProfile.h"
#include "TProfile2D.h"
#include "TTree.h"

void make_write_reference() {
  TH1::SetDefaultSumw2(false);
  TFile f("write_reference.root", "RECREATE", "", 0);

  TTree *limit = new TTree("limit", "limit");
  double L, E, M;
  int S, T, I, C;
  float a, b, q;
  limit->Branch("limit", &L, "limit/D");
  limit->Branch("limitErr", &E, "limitErr/D");
  limit->Branch("mh", &M, "mh/D");
  limit->Branch("syst", &S, "syst/I");
  limit->Branch("iToy", &T, "iToy/I");
  limit->Branch("iSeed", &I, "iSeed/I");
  limit->Branch("iChannel", &C, "iChannel/I");
  limit->Branch("t_cpu", &a, "t_cpu/F");
  limit->Branch("t_real", &b, "t_real/F");
  limit->Branch("quantileExpected", &q, "quantileExpected/F");
  double ls[3] = {1.5, 2.5, 3.5};
  float qs[3] = {0.025, 0.16, -1};
  for (int i = 0; i < 3; ++i) {
    L = ls[i]; E = 0; M = 120; S = 1; T = 0; I = 123456; C = 0; a = 0; b = 0; q = qs[i];
    limit->Fill();
  }

  TTree *types = new TTree("types", "every leaf type");
  bool o; Char_t i8; UChar_t u8; Short_t i16; UShort_t u16; Int_t i32; UInt_t u32; Long64_t i64; ULong64_t u64;
  Float_t f32; Double_t f64;
  types->Branch("o", &o, "o/O");
  types->Branch("i8", &i8, "i8/B");
  types->Branch("u8", &u8, "u8/b");
  types->Branch("i16", &i16, "i16/S");
  types->Branch("u16", &u16, "u16/s");
  types->Branch("i32", &i32, "i32/I");
  types->Branch("u32", &u32, "u32/i");
  types->Branch("i64", &i64, "i64/L");
  types->Branch("u64", &u64, "u64/l");
  types->Branch("f32", &f32, "f32/F");
  types->Branch("f64", &f64, "f64/D");
  bool os[3] = {true, false, true};
  Char_t i8s[3] = {-128, 0, 127};
  UChar_t u8s[3] = {0, 200, 255};
  Short_t i16s[3] = {-32768, 1, 32767};
  UShort_t u16s[3] = {0, 1, 65535};
  Int_t i32s[3] = {std::numeric_limits<Int_t>::min(), 0, std::numeric_limits<Int_t>::max()};
  UInt_t u32s[3] = {0, 1, std::numeric_limits<UInt_t>::max()};
  Long64_t i64s[3] = {std::numeric_limits<Long64_t>::min(), 0, std::numeric_limits<Long64_t>::max()};
  ULong64_t u64s[3] = {0, 1, std::numeric_limits<ULong64_t>::max()};
  Float_t f32s[3] = {-1.5f, 0.0f, 3.25e38f};
  Double_t f64s[3] = {-1e300, 0.5, 1e-300};
  for (int k = 0; k < 3; ++k) {
    o = os[k]; i8 = i8s[k]; u8 = u8s[k]; i16 = i16s[k]; u16 = u16s[k]; i32 = i32s[k]; u32 = u32s[k];
    i64 = i64s[k]; u64 = u64s[k]; f32 = f32s[k]; f64 = f64s[k];
    types->Fill();
  }

  TTree *empty = new TTree("empty", "empty");
  double x;
  empty->Branch("x", &x, "x/D");

  TH1F *th1f = new TH1F("th1f", "a TH1F", 2, 0, 2);
  th1f->Sumw2();
  th1f->SetBinContent(1, 1.0);
  th1f->SetBinContent(2, 2.5);
  th1f->SetBinError(1, 0.5);
  th1f->SetBinError(2, 0.25);
  th1f->ResetStats();

  TH1F *plain = new TH1F("th1f_plain", "no sumw2", 3, -1, 2);
  plain->SetBinContent(1, 4.0);
  plain->SetBinContent(2, 0.1);
  plain->SetBinContent(3, -2.0);
  plain->SetBinContent(4, 9.0);
  plain->ResetStats();

  double edges[4] = {0, 1, 3, 6};
  TH1D *var = new TH1D("th1d_var", "variable bins", 3, edges);
  var->GetXaxis()->SetTitle("m [GeV]");
  var->GetYaxis()->SetTitle("Events");
  var->SetBinContent(0, std::numeric_limits<double>::quiet_NaN());
  var->SetBinContent(1, 1.0);
  var->SetBinContent(2, 2.0);
  var->SetBinContent(3, 3.0);
  var->SetBinContent(4, std::numeric_limits<double>::infinity());
  var->ResetStats();
  var->SetEntries(42);

  TDirectory *A = f.mkdir("shapes_fit_b")->mkdir("A");
  A->cd();
  TH1F *total = new TH1F("total", "total", 2, 0, 2);
  total->Sumw2();
  total->SetBinContent(1, 1.0);
  total->SetBinContent(2, 2.5);
  total->SetBinError(1, 0.5);
  total->SetBinError(2, 0.25);
  total->ResetStats();
  TH1D *d = new TH1D("th1d", "a TH1D", 2, 0, 1);
  d->Sumw2();
  d->SetBinContent(0, 0.5);
  d->SetBinContent(1, 3.0);
  d->SetBinContent(2, -1.25);
  d->SetBinContent(3, 2.0);
  d->SetBinError(0, 0.5);
  d->SetBinError(1, 1.5);
  d->SetBinError(2, 0.75);
  d->SetBinError(3, 1.0);
  d->ResetStats();

  TDirectory *labels = f.mkdir("labels");
  labels->cd();
  TH1D *all = new TH1D("all", "every bin labelled", 3, 0, 3);
  all->Sumw2();
  const char *names[3] = {"ee", "emu", "mumu"};
  for (int k = 1; k <= 3; ++k) {
    all->GetXaxis()->SetBinLabel(k, names[k - 1]);
    all->SetBinContent(k, 2.0 * k);
    all->SetBinError(k, 0.5 * k);
  }
  all->ResetStats();
  TH1F *some = new TH1F("some", "two bins labelled", 4, 0, 2);
  some->GetXaxis()->SetBinLabel(3, "third");
  some->GetXaxis()->SetBinLabel(1, "first");
  some->SetBinContent(1, 1.0);
  some->SetBinContent(3, 4.0);
  some->ResetStats();
  TH2D *both = new TH2D("both", "labels on x and y;channel;region", 2, 0, 2, 3, 0, 3);
  both->GetXaxis()->SetBinLabel(1, "a");
  both->GetXaxis()->SetBinLabel(2, "b");
  both->GetYaxis()->SetBinLabel(1, "SR");
  both->GetYaxis()->SetBinLabel(3, "CR");
  for (int ix = 1; ix <= 2; ++ix)
    for (int iy = 1; iy <= 3; ++iy) both->SetBinContent(ix, iy, ix + 10 * iy);
  both->ResetStats();

  f.cd();
  TH2F *th2f = new TH2F("th2f", "a TH2F;x [cm];y [cm];entries", 3, 0, 3, 2, -1, 1);
  th2f->Sumw2();
  for (int ix = 0; ix <= 4; ++ix)
    for (int iy = 0; iy <= 3; ++iy) {
      th2f->SetBinContent(ix, iy, 0.5 * ix + iy);
      th2f->SetBinError(ix, iy, 0.25 * (ix + 1));
    }
  th2f->ResetStats();
  double xe[4] = {0, 1, 3, 6};
  TH2D *th2d_var = new TH2D("th2d_var", "variable x", 3, xe, 2, 0, 1);
  th2d_var->SetBinContent(1, 1, 3.0);
  th2d_var->SetBinContent(2, 1, -1.5);
  th2d_var->SetBinContent(3, 2, 7.0);
  th2d_var->SetBinContent(0, 2, 2.0);
  th2d_var->ResetStats();
  th2d_var->SetEntries(17);
  TH3F *th3f = new TH3F("th3f", "a TH3F;x;y;z", 2, 0, 2, 2, -2, 2, 2, 10, 20);
  th3f->Sumw2();
  for (int ix = 0; ix <= 3; ++ix)
    for (int iy = 0; iy <= 3; ++iy)
      for (int iz = 0; iz <= 3; ++iz) {
        th3f->SetBinContent(ix, iy, iz, ix + 2 * iy - iz);
        th3f->SetBinError(ix, iy, iz, 0.5 * (iz + 1));
      }
  th3f->ResetStats();
  double ye[3] = {-1, 0, 2}, ze[3] = {0, 0.25, 1};
  TH3D *th3d_var = new TH3D("th3d_var", "variable edges", 3, xe, 2, ye, 2, ze);
  th3d_var->GetZaxis()->SetBinLabel(1, "low");
  th3d_var->SetBinContent(1, 1, 1, 5.0);
  th3d_var->SetBinContent(3, 2, 2, -2.0);
  th3d_var->SetBinContent(2, 1, 2, 0.75);
  th3d_var->ResetStats();

  // integer kinds: each at the bottom and the top of its type, and a count in an overflow cell
  TDirectory *kinds = f.mkdir("kinds");
  kinds->cd();
  double lo[4] = {-128, -32768, -2147483648.0, -4611686018427387904.0};
  double hi[4] = {127, 32767, 2147483647, 4611686018427387904.0};
  TH1 *ints[12] = {new TH1C("th1c", "TH1C", 2, 0, 2), new TH1S("th1s", "TH1S", 2, 0, 2), new TH1I("th1i", "TH1I", 2, 0, 2),
                   new TH1L("th1l", "TH1L", 2, 0, 2), new TH2C("th2c", "TH2C", 2, 0, 2, 1, 0, 1), new TH2S("th2s", "TH2S", 2, 0, 2, 1, 0, 1),
                   new TH2I("th2i", "TH2I", 2, 0, 2, 1, 0, 1), new TH2L("th2l", "TH2L", 2, 0, 2, 1, 0, 1),
                   new TH3C("th3c", "TH3C", 2, 0, 2, 1, 0, 1, 1, 0, 1), new TH3S("th3s", "TH3S", 2, 0, 2, 1, 0, 1, 1, 0, 1),
                   new TH3I("th3i", "TH3I", 2, 0, 2, 1, 0, 1, 1, 0, 1), new TH3L("th3l", "TH3L", 2, 0, 2, 1, 0, 1, 1, 0, 1)};
  for (int k = 0; k < 12; ++k) {
    TH1 *h = ints[k];
    int last = h->GetNcells() - 1;
    h->SetBinContent(h->GetBin(1, 1, 1), lo[k % 4]);
    h->SetBinContent(h->GetBin(2, 1, 1), hi[k % 4]);
    h->SetBinContent(last, 3);
    if (k % 2) h->Sumw2();
    h->ResetStats();
  }

  TDirectory *graphs = f.mkdir("graphs");
  graphs->cd();
  double gx[3] = {1, 2.5, 4}, gy[3] = {-1, 0.5, 8}, gex[3] = {0.5, 0.25, 0}, gey[3] = {0.1, 0.2, 0.3};
  double gexh[3] = {0.75, 0, 1}, geyh[3] = {1, 2, 3};
  TGraph *g = new TGraph(3, gx, gy);
  g->SetName("g");
  g->SetTitle("a TGraph");
  graphs->Append(g);
  TGraph *none = new TGraph();
  none->SetName("none");
  none->SetTitle("no points");
  graphs->Append(none);
  TGraphErrors *ge = new TGraphErrors(3, gx, gy, gex, gey);
  ge->SetName("ge");
  ge->SetTitle("a TGraphErrors");
  graphs->Append(ge);
  TGraphAsymmErrors *gae = new TGraphAsymmErrors(3, gx, gy, gex, gexh, gey, geyh);
  gae->SetName("gae");
  gae->SetTitle("a TGraphAsymmErrors");
  gae->SetMinimum(-2);
  gae->SetMaximum(10);
  gae->SetHistogram(nullptr);  // SetMinimum and SetMaximum make the graph's histogram: not written here
  graphs->Append(gae);

  TDirectory *profiles = f.mkdir("profiles");
  profiles->cd();
  TProfile *p = new TProfile("p", "a TProfile;x;mean y", 3, 0, 3);
  double px[6] = {-0.5, 0.5, 0.5, 1.5, 2.5, 3.5}, py[6] = {1, 2, 4, -3, 0.5, 6};
  for (int k = 0; k < 6; ++k) p->Fill(px[k], py[k]);
  p->ResetStats();
  double pe[4] = {0, 1, 1.5, 4};
  TProfile *p_s = new TProfile("p_s", "spread", 3, pe, "s");
  for (int k = 0; k < 6; ++k) p_s->Fill(0.75 * k, py[k], 0.5 + k);
  p_s->ResetStats();
  TProfile2D *p2 = new TProfile2D("p2", "a TProfile2D", 2, 0, 2, 2, 0, 2);
  for (int k = 0; k < 8; ++k) p2->Fill(0.375 * k, 0.25 * k, k - 2.5, 1 + 0.5 * (k % 3));
  p2->ResetStats();

  f.Write();
  f.Close();
}
