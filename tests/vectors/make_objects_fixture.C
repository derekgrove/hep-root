// Write objects.root and objects_root_values.txt, the fixture of tests/objects.rs (run once; both are committed).
//
//   h1/{c,s,i,l,f,d}       TH1C, TH1S, TH1I, TH1L, TH1F, TH1D: fixed and variable bins, labelled axes (some bins),
//                          axis titles, weighted and unweighted fills, underflow and overflow, the three bin error
//                          options, a TH1C bin saturated at 127, a TH1L bin of 2^53 + 1, a function in fFunctions
//   h2/{c,s,i,l,f,d}       the TH2 kinds: variable bins on x or on y, labelled y axis, flow cells on both axes
//   h3/{c,s,i,l,f,d}       the TH3 kinds: variable bins on z or on x
//   profiles/{mean,s,i,g}  TProfile in each error mode, unweighted; {mean,s,i,g}_w the same filled with weights
//   profiles2d/...         TProfile2D likewise
//   eff/e1                 1D TEfficiency, unweighted, Wilson at 95%, a TH1D in its list of functions
//   eff/e1w                1D, weighted, Bayesian with a global prior and a per-bin prior on two bins
//   eff/e2                 2D, unweighted, Jeffrey prior, posterior mode
//   eff/e2w                2D, weighted, normal approximation
//   eff/e3                 3D, unweighted, defaults
//   graphs/{empty,many,errors,errors_empty,asymm,fitted}  TGraph (no points, 2000 points), TGraphErrors (with its
//                          fHistogram), TGraphErrors with no points, TGraphAsymmErrors, a TGraph with a fit
//   deep/a/b/{h2,p,g}      a TH2D, a TProfile and a TGraph, each written twice (two cycles); deep/a/b/e a TEfficiency
//   buffered               a TH1D written with fills still in its buffer (TH1::SetBuffer), which is not read
//   flushed, flushed_profile  an auto-binned TH1D and TProfile whose buffers TH1::BufferEmpty filled into the bins
//                          before writing: fBuffer[0] is then minus the number of fills, and the bins hold them
//
// objects_root_values.txt holds what ROOT returns for every object (GetBinContent and the fSumw2 of every cell,
// GetStats, TProfile::GetBinContent / GetBinError / GetBinEffectiveEntries of every cell, TEfficiency's settings,
// every graph point), printed with 17 significant digits, one fact per line.
//
// With ROOT 6.38 (6.38.04 wrote the committed files):
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_objects_fixture.C
//   mv objects.root objects_root_values.txt <repo>/tests/vectors/
#include <cstdio>
#include "TDirectory.h"
#include "TEfficiency.h"
#include "TF1.h"
#include "TFile.h"
#include "TGraph.h"
#include "TGraphAsymmErrors.h"
#include "TGraphErrors.h"
#include "TH1.h"
#include "TH2.h"
#include "TH3.h"
#include "TProfile.h"
#include "TProfile2D.h"

static FILE *out;

static void cells(const char *path, TH1 *h) {
  for (int cell = 0; cell < h->GetNcells(); ++cell) {
    double sumw2 = h->GetSumw2N() ? h->GetSumw2()->At(cell) : -1;
    fprintf(out, "cell %s %d %.17g %.17g\n", path, cell, h->GetBinContent(cell), sumw2);
  }
}

static void stats(const char *path, TH1 *h) {
  double s[13] = {0};
  h->GetStats(s);
  fprintf(out, "stats %s %.17g", path, h->GetEntries());
  int n = h->GetDimension() == 1 ? 4 : h->GetDimension() == 2 ? 7 : 11;
  for (int i = 0; i < n; ++i) fprintf(out, " %.17g", s[i]);
  fprintf(out, "\n");
}

static void histogram(const char *path, TH1 *h, bool filled_only = true) {
  cells(path, h);
  if (filled_only) stats(path, h);
  h->Write();
}

// The same fills for every kind: x through every bin and both flow cells.
static void fill1(TH1 *h, bool weighted) {
  double xs[] = {-1.0, 0.25, 0.75, 1.5, 2.5, 3.5, 3.75, 9.0};
  for (int i = 0; i < 8; ++i) {
    for (int k = 0; k <= i % 3; ++k) h->Fill(xs[i], weighted ? 0.5 + i : 1.0);
  }
}

static void fill2(TH2 *h, bool weighted) {
  for (int ix = 0; ix < 5; ++ix)
    for (int iy = 0; iy < 4; ++iy) {
      double x = -0.5 + ix, y = -0.5 + iy * 1.4;
      for (int k = 0; k < (ix + 2 * iy) % 4; ++k) h->Fill(x, y, weighted ? 1.5 + k + ix : 1.0);
    }
}

static void fill3(TH3 *h, bool weighted) {
  for (int ix = 0; ix < 4; ++ix)
    for (int iy = 0; iy < 5; ++iy)
      for (int iz = 0; iz < 4; ++iz) {
        double x = -0.5 + ix, y = -0.5 + iy, z = -0.5 + iz * 1.2;
        for (int k = 0; k < (ix + iy + 2 * iz) % 3; ++k) h->Fill(x, y, z, weighted ? 0.25 + k + iz : 1.0);
      }
}

static void profile_cells(const char *path, TProfile *p) {
  for (int cell = 0; cell < p->GetNcells(); ++cell)
    fprintf(out, "profile %s %d %.17g %.17g %.17g\n", path, cell, p->GetBinContent(cell), p->GetBinError(cell), p->GetBinEffectiveEntries(cell));
}

static void profile2d_cells(const char *path, TProfile2D *p) {
  for (int cell = 0; cell < p->GetNcells(); ++cell)
    fprintf(out, "profile %s %d %.17g %.17g %.17g\n", path, cell, p->GetBinContent(cell), p->GetBinError(cell), p->GetBinEffectiveEntries(cell));
}

// Fills for profiles: in bin 3 every y is 4 (no spread), so option "i" gives 1/sqrt(12 neff) there.
static void fill_profile(TProfile *p, bool weighted) {
  double xs[] = {-0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 2.5, 3.5, 5.0, 5.0};
  double ys[] = {1.0, 2.0, 3.5, -1.0, 10.0, 12.0, 4.0, 4.0, 4.0, 7.25, 3.0, 1.0};
  for (int i = 0; i < 12; ++i) {
    if (weighted)
      p->Fill(xs[i], ys[i], 0.5 + 0.75 * (i % 4));
    else
      p->Fill(xs[i], ys[i]);
  }
}

static void fill_profile2d(TProfile2D *p, bool weighted) {
  for (int ix = 0; ix < 4; ++ix)
    for (int iy = 0; iy < 4; ++iy)
      for (int k = 0; k < (ix + iy) % 3 + 1; ++k) {
        double z = (ix == 1 && iy == 1) ? 5.0 : 0.5 * k + ix - iy;
        if (weighted)
          p->Fill(-0.5 + ix, -0.5 + iy, z, 0.5 + k + 0.25 * ix);
        else
          p->Fill(-0.5 + ix, -0.5 + iy, z);
      }
}

static void efficiency(const char *path, TEfficiency *e) {
  fprintf(out, "eff %s %d %.17g %.17g %.17g %.17g %d %d %d %d %d %d\n", path, (int)e->GetStatisticOption(), e->GetConfidenceLevel(),
          e->GetBetaAlpha(), e->GetBetaBeta(), e->GetWeight(), e->UsesWeights(), e->UsesBayesianStat(),
          e->TestBit(BIT(15)), e->TestBit(BIT(16)), e->TestBit(BIT(17)),  // kPosteriorMode, kShortestInterval, kUseBinPrior (protected)
          e->GetDimension());
  for (int cell = 0; cell < e->GetTotalHistogram()->GetNcells(); ++cell)
    fprintf(out, "effbin %s %d %.17g %.17g\n", path, cell, e->GetBetaAlpha(cell), e->GetBetaBeta(cell));
  TString passed = TString(path) + "#passed", total = TString(path) + "#total";
  cells(passed, (TH1 *)e->GetPassedHistogram());
  cells(total, (TH1 *)e->GetTotalHistogram());
  e->SetDirectory(nullptr);  // a TEfficiency joins gDirectory whatever TH1::AddDirectory says; Close must not delete it
  e->Write();
}

static void graph(const char *path, TGraph *g) {
  fprintf(out, "graph %s %d %.17g %.17g\n", path, g->GetN(), g->GetMinimum(), g->GetMaximum());
  if (g->GetN() <= 10)
    for (int i = 0; i < g->GetN(); ++i)
      fprintf(out, "point %s %d %.17g %.17g %.17g %.17g %.17g %.17g\n", path, i, g->GetX()[i], g->GetY()[i], g->GetErrorXlow(i),
              g->GetErrorXhigh(i), g->GetErrorYlow(i), g->GetErrorYhigh(i));
  g->Write();
}

void make_objects_fixture() {
  TH1::AddDirectory(false);
  TH1::SetDefaultSumw2(false);
  out = fopen("objects_root_values.txt", "w");
  TFile f("objects.root", "RECREATE");

  // One dimension.
  TDirectory *h1 = f.mkdir("h1");
  h1->cd();
  TH1C c("c", "chars;x title c;entries", 4, 0, 4);
  fill1(&c, false);
  for (int k = 0; k < 130; ++k) c.Fill(2.5);  // saturates at 127
  c.GetXaxis()->SetBinLabel(1, "one");
  c.GetXaxis()->SetBinLabel(3, "three");
  histogram("h1/c", &c);
  double sedges[] = {0, 0.5, 2, 5};
  TH1S s("s", "shorts with variable bins", 3, sedges);
  s.Sumw2();
  fill1(&s, true);
  histogram("h1/s", &s);
  TH1I i("i", "ints, Poisson errors", 4, 0, 4);
  fill1(&i, false);
  i.SetBinErrorOption(TH1::kPoisson);
  histogram("h1/i", &i);
  TH1L l("l", "long64s, Poisson2 errors", 3, 0, 3);
  l.fArray[1] = 9007199254740993LL;  // 2^53 + 1, not a double: read back as 2^53
  l.fArray[2] = -4611686018427387904LL;
  l.fArray[4] = 7;
  l.SetEntries(3);
  l.SetBinErrorOption(TH1::kPoisson2);
  histogram("h1/l", &l, false);
  TH1F hf("f", "floats with a function", 4, 0, 4);
  hf.Sumw2();
  fill1(&hf, true);
  hf.GetYaxis()->SetTitle("events / bin");
  hf.GetListOfFunctions()->Add(new TF1("line", "pol1", 0, 4));
  histogram("h1/f", &hf);
  TH1D d("d", "doubles;x;y", 5, -1, 1.5);
  fill1(&d, false);
  d.GetXaxis()->SetBinLabel(2, "second");
  d.GetXaxis()->SetBinLabel(5, "fifth");
  d.GetXaxis()->SetBinLabel(4, "fourth");
  histogram("h1/d", &d);

  // Two dimensions.
  TDirectory *h2 = f.mkdir("h2");
  h2->cd();
  double yedges[] = {0, 1, 3, 4.5};
  double xedges[] = {-0.25, 0.5, 2, 3};
  TH2C c2("c", "chars;x;y", 3, 0, 3, 3, yedges);
  TH2S s2("s", "shorts", 3, xedges, 3, 0, 4.5);
  TH2I i2("i", "ints", 3, 0, 3, 3, 0, 4.5);
  TH2L l2("l", "long64s", 3, xedges, 3, yedges);
  TH2F f2("f", "floats", 3, 0, 3, 3, yedges);
  TH2D d2("d", "doubles", 3, xedges, 3, 0, 4.5);
  f2.Sumw2();
  d2.Sumw2();
  f2.GetYaxis()->SetBinLabel(2, "middle");
  f2.GetYaxis()->SetTitle("y of f");
  TH2 *twos[] = {&c2, &s2, &i2, &l2, &f2, &d2};
  const char *names[] = {"c", "s", "i", "l", "f", "d"};
  for (int k = 0; k < 6; ++k) {
    fill2(twos[k], k >= 4);
    histogram(TString::Format("h2/%s", names[k]), twos[k]);
  }

  // Three dimensions.
  TDirectory *h3 = f.mkdir("h3");
  h3->cd();
  double zedges[] = {0, 1.5, 4};
  double x3edges[] = {0, 0.5, 2};
  // TH3 constructors take fixed bins on every axis or variable bins on every axis; TAxis::Set makes one variable.
  TH3C c3("c", "chars", 2, 0, 2, 3, 0, 3, 2, 0, 4);
  c3.GetZaxis()->Set(2, zedges);
  TH3S s3("s", "shorts", 2, 0, 2, 3, 0, 3, 2, 0, 4);
  s3.GetXaxis()->Set(2, x3edges);
  TH3I i3("i", "ints", 2, 0, 2, 3, 0, 3, 2, 0, 4);
  TH3L l3("l", "long64s", 2, 0, 2, 3, 0, 3, 2, 0, 4);
  TH3F f3("f", "floats", 2, x3edges, 3, yedges, 2, zedges);
  TH3D d3("d", "doubles;x;y;z", 2, 0, 2, 3, 0, 3, 2, 0, 4);
  d3.GetZaxis()->Set(2, zedges);
  f3.Sumw2();
  d3.Sumw2();
  d3.GetZaxis()->SetBinLabel(1, "low");
  TH3 *threes[] = {&c3, &s3, &i3, &l3, &f3, &d3};
  for (int k = 0; k < 6; ++k) {
    fill3(threes[k], k >= 4);
    histogram(TString::Format("h3/%s", names[k]), threes[k]);
  }

  // Profiles in every error mode, with and without weights.
  const char *modes[] = {"", "s", "i", "g"};
  const char *mode_names[] = {"mean", "s", "i", "g"};
  TDirectory *pd = f.mkdir("profiles");
  TDirectory *pd2 = f.mkdir("profiles2d");
  for (int w = 0; w < 2; ++w)
    for (int m = 0; m < 4; ++m) {
      TString name = TString::Format("%s%s", mode_names[m], w ? "_w" : "");
      pd->cd();
      TProfile p(name, "a profile;x;mean y", 4, 0, 4, modes[m]);
      fill_profile(&p, w);
      profile_cells("profiles/" + name, &p);
      p.Write();
      pd2->cd();
      double pyedges[] = {0, 0.5, 1.5, 3};
      TProfile2D p2(name, "a 2D profile", 3, 0, 3, 3, pyedges, modes[m]);
      fill_profile2d(&p2, w);
      profile2d_cells("profiles2d/" + name, &p2);
      p2.Write();
    }

  // Efficiencies.
  TDirectory *ed = f.mkdir("eff");
  ed->cd();
  TEfficiency e1("e1", "1D;x;efficiency", 5, 0, 5);
  for (int k = 0; k < 40; ++k) e1.Fill(k % 3 != 0, -0.5 + (k * 3) % 7 + 0.25 * (k % 2));
  e1.SetStatisticOption(TEfficiency::kFWilson);
  e1.SetConfidenceLevel(0.95);
  // A histogram in the list of functions: the passed histogram's class tag then refers back into this list.
  e1.GetListOfFunctions()->Add(new TH1D("decoy", "in the list of functions", 2, 0, 1));
  efficiency("eff/e1", &e1);
  TEfficiency e1w("e1w", "1D weighted", 4, 0, 4);
  e1w.SetUseWeightedEvents();
  for (int k = 0; k < 30; ++k) e1w.FillWeighted(k % 4 != 1, 0.5 + 0.25 * (k % 5), -0.5 + k % 6);
  e1w.SetStatisticOption(TEfficiency::kBBayesian);
  e1w.SetBetaAlpha(2.0);
  e1w.SetBetaBeta(3.5);
  e1w.SetBetaBinParameters(1, 1.25, 4.0);
  e1w.SetBetaBinParameters(3, 0.5, 0.75);
  efficiency("eff/e1w", &e1w);
  TEfficiency e2("e2", "2D", 3, 0, 3, 2, 0, 2);
  for (int k = 0; k < 50; ++k) e2.Fill(k % 5 < 3, -0.5 + k % 5, 0.3 * (k % 7));
  e2.SetStatisticOption(TEfficiency::kBJeffrey);
  e2.SetPosteriorMode();
  efficiency("eff/e2", &e2);
  TEfficiency e2w("e2w", "2D weighted", 2, 0, 2, 3, 0, 3);
  e2w.SetUseWeightedEvents();
  for (int k = 0; k < 40; ++k) e2w.FillWeighted(k % 3 == 0, 1.0 + 0.5 * (k % 3), 0.4 * (k % 5) - 0.2, 0.7 * (k % 6) - 0.5);
  e2w.SetStatisticOption(TEfficiency::kFNormal);
  efficiency("eff/e2w", &e2w);
  TEfficiency e3("e3", "3D", 2, 0, 2, 2, 0, 2, 2, 0, 2);
  for (int k = 0; k < 30; ++k) e3.Fill(k % 2 == 0, 0.3 * (k % 7), 0.5 * (k % 5), 0.4 * (k % 6));
  efficiency("eff/e3", &e3);

  // Graphs.
  TDirectory *gd = f.mkdir("graphs");
  gd->cd();
  TGraph empty;
  empty.SetName("empty");
  empty.SetTitle("no points");
  graph("graphs/empty", &empty);
  TGraph many(2000);
  many.SetName("many");
  for (int k = 0; k < 2000; ++k) many.SetPoint(k, 0.25 * k, (k * 37) % 101 - 50);
  graph("graphs/many", &many);
  double gx[] = {1, 2, 3, 4, 5}, gy[] = {2.5, -1, 0, 4.75, 8}, gex[] = {0.5, 0.5, 0.25, 0, 1}, gey[] = {0.1, 0.2, 0.3, 0.4, 0.5};
  TGraphErrors errors(5, gx, gy, gex, gey);
  errors.SetName("errors");
  errors.SetTitle("symmetric errors");
  errors.GetHistogram();  // written with the graph as fHistogram
  graph("graphs/errors", &errors);
  TGraphErrors errors_empty;
  errors_empty.SetName("errors_empty");
  graph("graphs/errors_empty", &errors_empty);
  double exl[] = {0.1, 0.2, 0.3, 0.4}, exh[] = {0.5, 0.6, 0.7, 0.8}, eyl[] = {1, 2, 3, 4}, eyh[] = {1.5, 2.5, 3.5, 4.5};
  TGraphAsymmErrors asymm(4, gx, gy, exl, exh, eyl, eyh);
  asymm.SetName("asymm");
  asymm.SetTitle("asymmetric errors");
  graph("graphs/asymm", &asymm);
  TGraph fitted(5, gx, gy);
  fitted.SetName("fitted");
  fitted.Fit("pol1", "Q0");
  fitted.SetMinimum(-3);
  fitted.SetMaximum(9.5);
  graph("graphs/fitted", &fitted);

  // Nested directories, two cycles.
  TDirectory *deep = f.mkdir("deep")->mkdir("a")->mkdir("b");
  deep->cd();
  TH2D dh("h2", "written twice", 2, 0, 2, 2, 0, 2);
  dh.Fill(0.5, 0.5);
  cells("deep/a/b/h2;1", &dh);
  dh.Write();
  dh.Fill(1.5, 1.5, 3);
  histogram("deep/a/b/h2", &dh);
  TProfile dp("p", "written twice", 2, 0, 2);
  dp.Fill(0.5, 1);
  profile_cells("deep/a/b/p;1", &dp);
  dp.Write();
  dp.Fill(0.5, 3);
  profile_cells("deep/a/b/p", &dp);
  dp.Write();
  TGraph dg(1, gx, gy);
  dg.SetName("g");
  graph("deep/a/b/g;1", &dg);
  dg.SetPoint(1, 7, 8);
  graph("deep/a/b/g", &dg);
  TEfficiency de("e", "deep", 2, 0, 2);
  de.Fill(true, 0.5);
  de.Fill(false, 1.5);
  efficiency("deep/a/b/e", &de);

  f.cd();
  TH1D buffered("buffered", "fills still in the buffer", 3, 0, 3);
  buffered.SetBuffer(10);
  buffered.Fill(0.5);
  buffered.Fill(1.5);
  buffered.Write();
  TH1D flushed("flushed", "buffer emptied into the bins", 4, 0, 0);
  flushed.SetBuffer(20);
  for (int k = 0; k < 5; ++k) flushed.Fill(0.5 * k, 1 + k);
  flushed.BufferEmpty();
  histogram("flushed", &flushed);
  TProfile flushed_profile("flushed_profile", "buffer emptied into the bins", 3, 0.0, 0.0);
  flushed_profile.SetBuffer(20);
  for (int k = 0; k < 5; ++k) flushed_profile.Fill(0.75 * k, 2.0 * k - 1);
  flushed_profile.BufferEmpty();
  profile_cells("flushed_profile", &flushed_profile);
  flushed_profile.Write();
  f.Close();
  fclose(out);
}
