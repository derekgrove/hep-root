// Write histograms.root, the fixture of tests/histograms.rs (run once; the file is committed):
//
//   top             TH1D, 3 bins on [0, 3], weighted fills (fSumw2 kept), one underflow and one overflow fill
//   binA/sig        TH1F, 1 bin, two weighted fills: content 2.5, sum of squared weights 1.5^2 + 1^2 = 3.25
//   binA/bkg        TH1F, 1 bin, written twice: cycle 1 holds content 7, cycle 2 content 8 (and fSumw2 = 8 * 0.25)
//   binB/bkg        TH1D, 1 bin, four unweighted fills with fSumw2 off: content 4, no fSumw2
//   outer/inner/var TH1D, 4 variable-width bins with edges 0, 1, 3, 6, 10
//
// With any ROOT 6 (6.38.04 wrote the committed file):
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_histogram_fixture.C
//   mv histograms.root <repo>/tests/vectors/
#include "TDirectory.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH1F.h"

void make_histogram_fixture() {
  TH1::AddDirectory(false);
  TFile f("histograms.root", "RECREATE");

  TH1D top("top", "a top-level TH1D", 3, 0, 3);
  top.Sumw2();
  top.Fill(0.5, 1.0);
  top.Fill(1.5, 2.0);
  top.Fill(1.5, 0.5);
  top.Fill(2.5, -1.0);
  top.Fill(-1.0, 3.0);
  top.Fill(5.0, 4.0);
  f.cd();
  top.Write();

  TDirectory *a = f.mkdir("binA");
  a->cd();
  TH1F sig("sig", "signal", 1, 0, 1);
  sig.Sumw2();
  sig.Fill(0.5, 1.5);
  sig.Fill(0.5, 1.0);
  sig.Write();
  TH1F bkg("bkg", "background", 1, 0, 1);
  bkg.Sumw2();
  bkg.SetBinContent(1, 7);
  bkg.SetBinError(1, 0.5);
  bkg.Write();
  bkg.SetBinContent(1, 8);
  bkg.SetBinError(1, 2 * 0.5 * 1.4142135623730951);
  bkg.Write();

  TH1::SetDefaultSumw2(false);
  TDirectory *b = f.mkdir("binB");
  b->cd();
  TH1D plain("bkg", "unweighted", 1, 0, 1);
  for (int i = 0; i < 4; ++i) plain.Fill(0.5);
  plain.Write();

  TDirectory *inner = f.mkdir("outer")->mkdir("inner");
  inner->cd();
  double edges[5] = {0, 1, 3, 6, 10};
  TH1D var("var", "variable bins", 4, edges);
  var.Fill(0.5);
  var.Fill(2.0, 2.0);
  var.Fill(4.0, 3.0);
  var.Fill(9.0, 4.0);
  var.Write();
  f.Close();
}
