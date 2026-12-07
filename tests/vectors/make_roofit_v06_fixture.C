// Writes a Combine-style RooFit / RooStats v0.6.0 test fixture and ROOT 6.38 ground-truth values:
//
//     cd tests/vectors && root -l -b -q 'make_roofit_v06_fixture.C("roofit_v06.root", "roofit_v06_values.txt")'
//
// Contains:
//   - Workspace `w`: RooDataHist (variable binning + uniform binning + unweighted + sumw2),
//     RooDataSet (vector unweighted & weighted+asym-errors, tree unweighted & weighted+errors),
//     RooHistPdf (with interpolation order), RooFormulaVar (with dependents & servers),
//     RooStats::ModelConfig (POI, nuisances, observables, global/conditional observables,
//     constraints, prior, proto-data, snapshot), plus generic HypoTestResult & HypoTestInverterResult.
//   - Workspace `w_alt`: modified version of `w` for Workspace::diff tests.
//   - Standalone keys: RooDataHist (variable binning + range binning), RooDataSet (vector & tree),
//     RooHistPdf, RooFormulaVar, RooStats::ModelConfig, RooStats::HypoTestResult (with & without
//     SamplingDistributions), RooStats::HypoTestInverterResult (asymptotic & toy-based with bands).

#include "RooAddPdf.h"
#include "RooArgList.h"
#include "RooArgSet.h"
#include "RooBinning.h"
#include "RooCategory.h"
#include "RooDataHist.h"
#include "RooDataSet.h"
#include "RooExponential.h"
#include "RooFormulaVar.h"
#include "RooGaussian.h"
#include "RooHistPdf.h"
#include "RooMsgService.h"
#include "RooPoisson.h"
#include "RooProdPdf.h"
#include "RooRandom.h"
#include "RooRangeBinning.h"
#include "RooRealVar.h"
#include "RooUniform.h"
#include "RooWorkspace.h"
#include "RooStats/AsymptoticCalculator.h"
#include "RooStats/HypoTestInverter.h"
#include "RooStats/HypoTestInverterResult.h"
#include "RooStats/HypoTestResult.h"
#include "RooStats/ModelConfig.h"
#include "RooStats/SamplingDistribution.h"
#include "TFile.h"

#include <cstdio>
#include <vector>

namespace {

struct HTIRAccess : RooStats::HypoTestInverterResult {
   static void addExp(RooStats::HypoTestInverterResult *r, RooStats::SamplingDistribution *sd)
   {
      static_cast<HTIRAccess *>(r)->fExpPValues.Add(sd);
   }
};

static void put_d(FILE *out, const char *key, double v) { fprintf(out, "%s %.17g\n", key, v); }
static void put_i(FILE *out, const char *key, long long v) { fprintf(out, "%s %lld\n", key, v); }
static void put_s(FILE *out, const char *key, const char *v) { fprintf(out, "%s %s\n", key, v); }

static void dump_data_hist(FILE *out, const char *prefix, RooDataHist &dh)
{
   fprintf(out, "%s.name %s\n", prefix, dh.GetName());
   fprintf(out, "%s.title %s\n", prefix, dh.GetTitle());
   put_i(out, (std::string(prefix) + ".numEntries").c_str(), dh.numEntries());
   put_d(out, (std::string(prefix) + ".sumEntries").c_str(), dh.sumEntries());
   fprintf(out, "%s.weights", prefix);
   for (int i = 0; i < dh.numEntries(); ++i) fprintf(out, " %.17g", dh.weight(i));
   fprintf(out, "\n");
   fprintf(out, "%s.sumw2", prefix);
   if (dh.sumW2Array()) {
      for (int i = 0; i < dh.numEntries(); ++i) fprintf(out, " %.17g", dh.sumW2Array()[i]);
   }
   fprintf(out, "\n");
   fprintf(out, "%s.bin_errors", prefix);
   for (int i = 0; i < dh.numEntries(); ++i) {
      dh.get(i);
      fprintf(out, " %.17g", dh.weightError(RooAbsData::SumW2));
   }
   fprintf(out, "\n");
   fprintf(out, "%s.bin_volumes", prefix);
   for (int i = 0; i < dh.numEntries(); ++i) fprintf(out, " %.17g", dh.binVolume(i));
   fprintf(out, "\n");
}

static void dump_data_set(FILE *out, const char *prefix, RooDataSet &ds)
{
   fprintf(out, "%s.name %s\n", prefix, ds.GetName());
   fprintf(out, "%s.title %s\n", prefix, ds.GetTitle());
   put_i(out, (std::string(prefix) + ".numEntries").c_str(), ds.numEntries());
   put_d(out, (std::string(prefix) + ".sumEntries").c_str(), ds.sumEntries());
   fprintf(out, "%s.weighted %d\n", prefix, ds.isWeighted() ? 1 : 0);
   if (ds.weightVar()) {
      fprintf(out, "%s.weightVar %s\n", prefix, ds.weightVar()->GetName());
   }
   if (ds.isWeighted()) {
      fprintf(out, "%s.weights", prefix);
      for (int i = 0; i < ds.numEntries(); ++i) {
         ds.get(i);
         fprintf(out, " %.17g", ds.weight());
      }
      fprintf(out, "\n");
      fprintf(out, "%s.werr_lo", prefix);
      for (int i = 0; i < ds.numEntries(); ++i) {
         ds.get(i);
         double lo = 0, hi = 0;
         ds.weightError(lo, hi, RooAbsData::SumW2);
         fprintf(out, " %.17g", lo);
      }
      fprintf(out, "\n");
      fprintf(out, "%s.werr_hi", prefix);
      for (int i = 0; i < ds.numEntries(); ++i) {
         ds.get(i);
         double lo = 0, hi = 0;
         ds.weightError(lo, hi, RooAbsData::SumW2);
         fprintf(out, " %.17g", hi);
      }
      fprintf(out, "\n");
   }
   for (auto *arg : *ds.get()) {
      if (dynamic_cast<RooRealVar *>(arg)) {
         fprintf(out, "%s.col.%s", prefix, arg->GetName());
         for (int i = 0; i < ds.numEntries(); ++i) {
            const RooArgSet *row = ds.get(i);
            fprintf(out, " %.17g", static_cast<const RooRealVar *>(row->find(arg->GetName()))->getVal());
         }
         fprintf(out, "\n");
      } else if (dynamic_cast<RooCategory *>(arg)) {
         fprintf(out, "%s.col.%s", prefix, arg->GetName());
         for (int i = 0; i < ds.numEntries(); ++i) {
            const RooArgSet *row = ds.get(i);
            fprintf(out, " %d", static_cast<const RooCategory *>(row->find(arg->GetName()))->getCurrentIndex());
         }
         fprintf(out, "\n");
      }
   }
}

struct HTRAccess : RooStats::HypoTestResult {
   static double rawNullErr(const RooStats::HypoTestResult *r) { return static_cast<const HTRAccess *>(r)->fNullPValueError; }
   static double rawAltErr(const RooStats::HypoTestResult *r) { return static_cast<const HTRAccess *>(r)->fAlternatePValueError; }
};

static void dump_htr(FILE *out, const char *prefix, const RooStats::HypoTestResult &r)
{
   fprintf(out, "%s.name %s\n", prefix, r.GetName());
   put_d(out, (std::string(prefix) + ".nullP").c_str(), r.NullPValue());
   put_d(out, (std::string(prefix) + ".altP").c_str(), r.AlternatePValue());
   put_d(out, (std::string(prefix) + ".nullPErr").c_str(), HTRAccess::rawNullErr(&r));
   put_d(out, (std::string(prefix) + ".altPErr").c_str(), HTRAccess::rawAltErr(&r));
   put_d(out, (std::string(prefix) + ".tsData").c_str(), r.GetTestStatisticData());
   put_d(out, (std::string(prefix) + ".CLb").c_str(), r.CLb());
   put_d(out, (std::string(prefix) + ".CLsb").c_str(), r.CLsplusb());
   put_d(out, (std::string(prefix) + ".CLs").c_str(), r.CLs());
   fprintf(out, "%s.flags %d %d\n", prefix, r.GetPValueIsRightTail() ? 1 : 0, r.GetBackGroundIsAlt() ? 1 : 0);
}

static void dump_htir(FILE *out, const char *prefix, RooStats::HypoTestInverterResult &r)
{
   fprintf(out, "%s.name %s\n", prefix, r.GetName());
   put_d(out, (std::string(prefix) + ".CL").c_str(), r.ConfidenceLevel());
   put_i(out, (std::string(prefix) + ".nPoints").c_str(), r.ArraySize());
   put_d(out, (std::string(prefix) + ".upperLimit").c_str(), r.UpperLimit());
   put_d(out, (std::string(prefix) + ".upperLimitErr").c_str(), r.UpperLimitEstimatedError());
   put_d(out, (std::string(prefix) + ".lowerLimit").c_str(), r.LowerLimit());
   put_d(out, (std::string(prefix) + ".lowerLimitErr").c_str(), r.LowerLimitEstimatedError());
   put_d(out, (std::string(prefix) + ".expM2").c_str(), r.GetExpectedUpperLimit(-2));
   put_d(out, (std::string(prefix) + ".expM1").c_str(), r.GetExpectedUpperLimit(-1));
   put_d(out, (std::string(prefix) + ".exp0").c_str(), r.GetExpectedUpperLimit(0));
   put_d(out, (std::string(prefix) + ".expP1").c_str(), r.GetExpectedUpperLimit(1));
   put_d(out, (std::string(prefix) + ".expP2").c_str(), r.GetExpectedUpperLimit(2));
   fprintf(out, "%s.x", prefix);
   for (int i = 0; i < r.ArraySize(); ++i) fprintf(out, " %.17g", r.GetXValue(i));
   fprintf(out, "\n");
   fprintf(out, "%s.y", prefix);
   for (int i = 0; i < r.ArraySize(); ++i) fprintf(out, " %.17g", r.GetYValue(i));
   fprintf(out, "\n");
}

} // namespace

void make_roofit_v06_fixture(const char *file = "roofit_v06.root", const char *values = "roofit_v06_values.txt")
{
   using namespace RooFit;
   RooMsgService::instance().setGlobalKillBelow(RooFit::ERROR);
   RooRandom::randomGenerator()->SetSeed(202606);

   // =========================================================================
   // 1. Primary Combine-style workspace `w`
   // =========================================================================
   RooWorkspace w("w", "Combine-style v0.6 workspace");

   RooRealVar mass("mass", "diphoton mass", 100.0, 160.0);
   mass.setBins(12);

   double pt_edges[] = {0.0, 20.0, 50.0, 100.0, 200.0};
   RooBinning pt_binning(4, pt_edges, "pt_var_bins");
   RooRealVar pt("pt", "transverse momentum", 0.0, 200.0);
   pt.setBinning(pt_binning);

   RooCategory channel("channel", "analysis channel");
   channel.defineType("sr", 0);
   channel.defineType("cr", 1);
   channel.setLabel("sr");

   RooRealVar r("r", "signal strength", 1.0, 0.0, 10.0);
   r.setError(0.25);
   RooRealVar lumi("lumi", "luminosity nuisance", 1.0, 0.8, 1.2);
   lumi.setError(0.05);
   RooRealVar jes("jes", "jet energy scale", 0.0, -3.0, 3.0);
   jes.setError(1.0);
   RooRealVar bkg_slope("bkg_slope", "exponential slope", -0.02, -0.2, 0.0);

   RooRealVar lumi_obs("lumi_obs", "global lumi observable", 1.0, 0.5, 1.5);
   lumi_obs.setConstant(true);
   RooRealVar jes_obs("jes_obs", "global jes observable", 0.0, -5.0, 5.0);
   jes_obs.setConstant(true);
   RooRealVar lumi_sigma("lumi_sigma", "lumi uncertainty", 0.05);
   lumi_sigma.setConstant(true);
   RooRealVar jes_sigma("jes_sigma", "jes uncertainty", 1.0);
   jes_sigma.setConstant(true);

   RooRealVar sig_nom("sig_nom", "nominal signal yield", 25.0);
   sig_nom.setConstant(true);
   RooRealVar bkg_nom("bkg_nom", "nominal background yield", 120.0);
   bkg_nom.setConstant(true);

   // RooFormulaVar with multiple dependencies & servers
   RooFormulaVar sig_yield("sig_yield", "signal yield formula", "@0*@1*@2", RooArgList(r, sig_nom, lumi));
   RooFormulaVar bkg_yield("bkg_yield", "background yield formula", "@0*(1.0+0.1*@1)", RooArgList(bkg_nom, jes));

   // Signal template RooDataHist + RooHistPdf (with interpolation order 1)
   RooDataHist sig_template("sig_template", "signal mass template", RooArgSet(mass));
   double sig_wgts[12] = {0.2, 0.5, 1.2, 3.0, 6.5, 8.2, 6.0, 2.8, 1.1, 0.4, 0.2, 0.1};
   for (int i = 0; i < 12; ++i) {
      mass.setVal(102.5 + 5.0 * i);
      sig_template.add(RooArgSet(mass), sig_wgts[i], sig_wgts[i] * 0.25);
   }
   RooHistPdf sig_pdf("sig_pdf", "signal histogram pdf", RooArgSet(mass), sig_template, 1);
   sig_pdf.setUnitNorm(true);
   sig_pdf.setCdfBoundaries(false);

   RooExponential bkg_pdf("bkg_pdf", "background exponential", mass, bkg_slope);
   RooAddPdf model_sb("model_sb", "signal plus background", RooArgList(sig_pdf, bkg_pdf), RooArgList(sig_yield, bkg_yield));

   RooGaussian lumi_constr("lumi_constr", "lumi constraint", lumi_obs, lumi, lumi_sigma);
   RooGaussian jes_constr("jes_constr", "jes constraint", jes_obs, jes, jes_sigma);
   RooProdPdf model("model", "full likelihood model", RooArgList(model_sb, lumi_constr, jes_constr));
   RooUniform prior_pdf("prior_pdf", "flat prior on r", RooArgSet(r));

   // Extra node whose class will differ in w_alt (RooGaussian here vs RooExponential in w_alt)
   RooRealVar probe_mean("probe_mean", "probe mean", 125.0, 100.0, 160.0);
   RooRealVar probe_sigma("probe_sigma", "probe sigma", 4.0, 0.5, 20.0);
   RooGaussian probe_node("probe_node", "class-change probe", mass, probe_mean, probe_sigma);

   w.import(model);
   w.import(prior_pdf);
   w.import(pt);
   w.import(channel);
   w.import(probe_node);

   // data_obs: 2D RooDataHist on (pt [variable binning], channel [category]) with non-unit weights & sumw2
   RooDataHist data_obs("data_obs", "observed binned data", RooArgSet(pt, channel));
   double pt_centers[4] = {10.0, 35.0, 75.0, 150.0};
   double obs_sr[4] = {14.5, 22.0, 11.25, 4.75};
   double obs_cr[4] = {30.0, 41.5, 19.0, 8.25};
   for (int i = 0; i < 4; ++i) {
      pt.setVal(pt_centers[i]);
      channel.setLabel("sr");
      data_obs.add(RooArgSet(pt, channel), obs_sr[i], obs_sr[i] * 1.5);
      channel.setLabel("cr");
      data_obs.add(RooArgSet(pt, channel), obs_cr[i], obs_cr[i] * 1.25);
   }

   // asimov: 1D uniform-binned RooDataHist on mass with fractional weights + sumw2
   RooDataHist asimov("asimov", "asimov expected dataset", RooArgSet(mass));
   for (int i = 0; i < 12; ++i) {
      mass.setVal(102.5 + 5.0 * i);
      double wgt = 10.0 + 0.5 * i + sig_wgts[i];
      asimov.add(RooArgSet(mass), wgt, wgt * 0.5);
   }

   // data_unw: 1D uniform-binned RooDataHist with unit weights (sumw2 not stored!)
   RooDataHist data_unw("data_unw", "unweighted integer counts", RooArgSet(mass));
   int counts[12] = {1, 0, 3, 2, 5, 4, 2, 1, 0, 2, 1, 0};
   for (int i = 0; i < 12; ++i) {
      mass.setVal(102.5 + 5.0 * i);
      for (int k = 0; k < counts[i]; ++k) data_unw.add(RooArgSet(mass));
   }

   // Vector-stored RooDataSet: unweighted
   RooDataSet ds_vec_unw("ds_vec_unw", "unweighted vector dataset", RooArgSet(mass, channel));
   for (int i = 0; i < 8; ++i) {
      mass.setVal(105.0 + 6.5 * i);
      channel.setIndex(i % 2);
      ds_vec_unw.add(RooArgSet(mass, channel));
   }

   // Vector-stored RooDataSet: weighted with symmetric & asymmetric weight errors
   RooRealVar evt_w("evt_w", "event weight", 0.0, 100.0);
   RooDataSet ds_vec_wgt("ds_vec_wgt", "weighted vector dataset", RooArgSet(mass, channel, evt_w),
                         WeightVar("evt_w"), StoreError(RooArgSet(evt_w)), StoreAsymError(RooArgSet(evt_w)));
   for (int i = 0; i < 6; ++i) {
      mass.setVal(104.0 + 8.0 * i);
      channel.setIndex(i % 2);
      if (i % 2 == 0) {
         ds_vec_wgt.add(RooArgSet(mass, channel), 1.5 + 0.5 * i, 0.25 + 0.05 * i);
      } else {
         ds_vec_wgt.add(RooArgSet(mass, channel), 2.0 + 0.4 * i, -(0.2 + 0.05 * i), 0.35 + 0.05 * i);
      }
   }

   // Tree-stored RooDataSet: unweighted & weighted with errors
   RooAbsData::setDefaultStorageType(RooAbsData::Tree);
   RooDataSet ds_tree_unw("ds_tree_unw", "unweighted tree dataset", RooArgSet(mass, channel));
   for (int i = 0; i < 8; ++i) {
      mass.setVal(106.0 + 6.0 * i);
      channel.setIndex((i + 1) % 2);
      ds_tree_unw.add(RooArgSet(mass, channel));
   }
   RooDataSet ds_tree_wgt("ds_tree_wgt", "weighted tree dataset", RooArgSet(mass, channel, evt_w),
                          WeightVar("evt_w"), StoreError(RooArgSet(evt_w)), StoreAsymError(RooArgSet(evt_w)));
   for (int i = 0; i < 6; ++i) {
      mass.setVal(108.0 + 7.5 * i);
      channel.setIndex(i % 2);
      if (i % 2 == 0) {
         ds_tree_wgt.add(RooArgSet(mass, channel), 0.75 + 0.25 * i, 0.1 * (i + 1));
      } else {
         ds_tree_wgt.add(RooArgSet(mass, channel), 1.25 + 0.3 * i, -(0.15 + 0.02 * i), 0.28 + 0.03 * i);
      }
   }
   RooAbsData::setDefaultStorageType(RooAbsData::Vector);

   w.import(data_obs);
   w.import(asimov);
   w.import(data_unw);
   w.import(ds_vec_unw);
   w.import(ds_vec_wgt);
   w.import(ds_tree_unw);
   w.import(ds_tree_wgt);

   // ModelConfig attached to workspace `w`
   RooStats::ModelConfig mc("ModelConfig", "Combine S+B model config", &w);
   mc.SetPdf(*w.pdf("model"));
   mc.SetPriorPdf(*w.pdf("prior_pdf"));
   mc.SetProtoData(*w.data("ds_vec_unw"));
   mc.SetParametersOfInterest(RooArgSet(*w.var("r")));
   mc.SetNuisanceParameters(RooArgSet(*w.var("lumi"), *w.var("jes"), *w.var("bkg_slope")));
   mc.SetObservables(RooArgSet(*w.var("mass"), *w.cat("channel")));
   mc.SetGlobalObservables(RooArgSet(*w.var("lumi_obs"), *w.var("jes_obs")));
   mc.SetConditionalObservables(RooArgSet(*w.var("pt")));
   mc.SetConstraintParameters(RooArgSet(*w.var("lumi"), *w.var("jes")));
   mc.SetExternalConstraints(RooArgSet(*w.pdf("lumi_constr")));
   w.var("r")->setVal(1.0);
   mc.SetSnapshot(RooArgSet(*w.var("r")));
   w.import(mc);

   w.saveSnapshot("prefit", RooArgSet(*w.var("r"), *w.var("lumi"), *w.var("jes"), *w.var("bkg_slope")));
   w.defineSet("nuisances", "lumi,jes,bkg_slope");

   // =========================================================================
   // 2. RooStats HypoTestResult & HypoTestInverterResult (asymptotic & toy)
   // =========================================================================
   // Standalone HypoTestResult with SamplingDistributions
   std::vector<double> null_samples = {-1.2, -0.5, 0.1, 0.4, 0.8, 1.1, 1.5, 2.0, 2.6, 3.3};
   std::vector<double> alt_samples  = {0.2, 0.7, 1.2, 1.8, 2.3, 2.9, 3.5, 4.1, 4.8, 5.5};
   std::vector<double> alt_weights  = {1.0, 1.0, 1.5, 1.0, 2.0, 1.0, 1.0, 0.5, 1.0, 1.0};
   auto *null_sd = new RooStats::SamplingDistribution("null_dist", "S+B test stat", null_samples, "q_mu");
   auto *alt_sd = new RooStats::SamplingDistribution("alt_dist", "B-only test stat", alt_samples, alt_weights, "q_mu");

   RooStats::HypoTestResult standalone_htr("standalone_htr");
   standalone_htr.SetTitle("toy hypothesis test");
   standalone_htr.SetBackgroundAsAlt(true);
   standalone_htr.SetPValueIsRightTail(true);
   standalone_htr.SetNullDistribution(null_sd);
   standalone_htr.SetAltDistribution(alt_sd);
   standalone_htr.SetTestStatisticData(1.9);

   // Second HypoTestResult with background_is_alt = false, left tail, explicit p-values
   RooStats::HypoTestResult standalone_htr_alt("standalone_htr_alt", 0.62, 0.031);
   standalone_htr_alt.SetTitle("direct p-value test");
   standalone_htr_alt.SetBackgroundAsAlt(false);
   standalone_htr_alt.SetPValueIsRightTail(false);
   standalone_htr_alt.SetNullPValueError(0.015);
   standalone_htr_alt.SetAltPValueError(0.004);
   standalone_htr_alt.SetTestStatisticData(-1.85);

   // Asymptotic HypoTestInverterResult from real counting model
   RooWorkspace w_cnt("w_cnt", "counting model");
   w_cnt.factory("Poisson::pdf(nobs[5,0,50], sum::mu(s[1,0,20], b[3]))");
   w_cnt.factory("Gaussian::constraint(b0[3,0,20], b, sigma_b[0.5])");
   w_cnt.factory("PROD::model(pdf, constraint)");
   w_cnt.var("b")->setRange(0.1, 20.0);
   w_cnt.var("b0")->setConstant(true);
   w_cnt.var("sigma_b")->setConstant(true);

   RooStats::ModelConfig sb_mc("sb_mc", &w_cnt);
   sb_mc.SetPdf(*w_cnt.pdf("model"));
   sb_mc.SetParametersOfInterest(RooArgSet(*w_cnt.var("s")));
   sb_mc.SetObservables(RooArgSet(*w_cnt.var("nobs")));
   sb_mc.SetNuisanceParameters(RooArgSet(*w_cnt.var("b")));
   sb_mc.SetGlobalObservables(RooArgSet(*w_cnt.var("b0")));
   w_cnt.var("s")->setVal(1.0);
   sb_mc.SetSnapshot(RooArgSet(*w_cnt.var("s")));

   RooStats::ModelConfig b_mc(*sb_mc.Clone("b_mc"));
   w_cnt.var("s")->setVal(0.0);
   b_mc.SetSnapshot(RooArgSet(*w_cnt.var("s")));

   RooDataSet cnt_data("cnt_data", "counting data", RooArgSet(*w_cnt.var("nobs")));
   w_cnt.var("nobs")->setVal(5.0);
   cnt_data.add(RooArgSet(*w_cnt.var("nobs")));

   RooStats::AsymptoticCalculator ac(cnt_data, b_mc, sb_mc);
   ac.SetOneSided(true);
   RooStats::HypoTestInverter inv(ac);
   inv.SetConfidenceLevel(0.95);
   inv.UseCLs(true);
   inv.SetFixedScan(10, 0.5, 15.0);
   RooStats::HypoTestInverterResult *htir_asym = inv.GetInterval();
   htir_asym->SetName("standalone_htir_asym");
   htir_asym->SetTitle("asymptotic CLs scan");
   // Evaluate observed limits before writing so fUpperLimit/fLowerLimit are cached in SimpleInterval
   (void)htir_asym->UpperLimit();
   (void)htir_asym->LowerLimit();

   // Toy-based HypoTestInverterResult with SamplingDistributions + explicit fExpPValues
   RooRealVar poi_toy("poi_toy", "scanned POI", 1.0, 0.0, 10.0);
   RooStats::HypoTestInverterResult htir_toy("standalone_htir_toy", poi_toy, 0.95);
   htir_toy.SetTitle("toy CLs scan");
   htir_toy.UseCLs(true);
   double toy_xs[6] = {0.5, 1.5, 2.5, 3.5, 4.5, 5.5};
   for (int i = 0; i < 6; ++i) {
      std::vector<double> nv, av, ev;
      for (int k = 0; k < 25; ++k) {
         nv.push_back(0.1 * k - 0.45 * i);
         av.push_back(0.1 * k);
         double frac = (k + 0.5) / 25.0;
         ev.push_back(std::min(1.0, std::max(1e-6, (0.04 + 0.92 * frac) * std::pow(0.42, i))));
      }
      RooStats::HypoTestResult pt_res(Form("pt_%d", i));
      pt_res.SetBackgroundAsAlt(true);
      pt_res.SetPValueIsRightTail(true);
      auto *nsd = new RooStats::SamplingDistribution(Form("n_%d", i), "null", nv);
      auto *asd = new RooStats::SamplingDistribution(Form("a_%d", i), "alt", av);
      pt_res.SetNullDistribution(nsd);
      pt_res.SetAltDistribution(asd);
      pt_res.SetTestStatisticData(1.1);
      htir_toy.Add(toy_xs[i], pt_res);
      auto *esd = new RooStats::SamplingDistribution(Form("exp_%d", i), "expected CLs", ev);
      HTIRAccess::addExp(&htir_toy, esd);
   }
   (void)htir_toy.UpperLimit();
   (void)htir_toy.LowerLimit();

   // Also import HypoTestResult & HypoTestInverterResult into `w` as generic objects!
   RooStats::HypoTestResult htr_in_ws(standalone_htr);
   htr_in_ws.SetName("htr_in_ws");
   w.import(htr_in_ws);
   RooStats::HypoTestInverterResult htir_in_ws(*htir_asym, "htir_in_ws");
   w.import(htir_in_ws);

   // =========================================================================
   // 3. Modified workspace `w_alt` for Workspace::diff tests
   // =========================================================================
   RooWorkspace w_alt("w_alt", "modified workspace for diff");
   RooRealVar mass_a("mass", "diphoton mass", 100.0, 160.0);
   mass_a.setBins(12);
   RooRealVar r_a("r", "signal strength", 1.85, 0.0, 15.0);
   r_a.setError(0.40);
   RooRealVar lumi_a("lumi", "luminosity nuisance", 1.0, 0.8, 1.2);
   lumi_a.setError(0.05);
   lumi_a.setConstant(true); // changed constant flag!
   RooRealVar jes_a("jes", "jet energy scale", 0.0, -3.0, 3.0);
   jes_a.setError(1.0);
   RooRealVar extra_var("extra_var", "added variable", 4.25, 0.0, 10.0);
   RooRealVar probe_tau("probe_tau", "probe slope", -0.05, -1.0, 0.0);
   // Same node name `probe_node`, different class (`RooExponential` vs `RooGaussian` in `w`)!
   RooExponential probe_node_a("probe_node", "class-change probe", mass_a, probe_tau);

   RooCategory channel_a("channel", "analysis channel");
   channel_a.defineType("sr", 0);
   channel_a.defineType("cr", 1);
   channel_a.defineType("vr", 2); // added state!
   channel_a.setLabel("cr");      // changed current index!

   RooCategory cat_added("cat_added", "new category");
   cat_added.defineType("low", 0);
   cat_added.defineType("high", 1);

   w_alt.import(probe_node_a);
   w_alt.import(r_a);
   w_alt.import(lumi_a);
   w_alt.import(jes_a);
   w_alt.import(extra_var);
   w_alt.import(channel_a);
   w_alt.import(cat_added);

   // Modified `asimov` dataset (different weights -> different sum_entries) & added `ds_extra`
   RooDataHist asimov_a("asimov", "asimov expected dataset", RooArgSet(mass_a));
   for (int i = 0; i < 12; ++i) {
      mass_a.setVal(102.5 + 5.0 * i);
      asimov_a.add(RooArgSet(mass_a), 20.0 + i);
   }
   RooDataSet ds_extra("ds_extra", "extra dataset", RooArgSet(mass_a));
   for (int i = 0; i < 3; ++i) {
      mass_a.setVal(110.0 + 10.0 * i);
      ds_extra.add(RooArgSet(mass_a));
   }
   w_alt.import(asimov_a);
   w_alt.import(ds_extra);

   // Modified `prefit` snapshot (different r value and members) + added `postfit` snapshot
   w_alt.saveSnapshot("prefit", RooArgSet(*w_alt.var("r"), *w_alt.var("lumi"), *w_alt.var("jes"), *w_alt.var("extra_var")));
   w_alt.var("r")->setVal(2.1);
   w_alt.saveSnapshot("postfit", RooArgSet(*w_alt.var("r")));

   // =========================================================================
   // 4. Standalone keys
   // =========================================================================
   // Standalone RooDataHist with variable binning + explicit asym errors on one bin
   RooDataHist standalone_dh("standalone_dh", "variable binned standalone hist", RooArgSet(pt));
   for (int i = 0; i < 4; ++i) {
      pt.setVal(pt_centers[i]);
      if (i < 3) {
         standalone_dh.add(RooArgSet(pt), 5.0 * (i + 1) + 0.5, (i + 1) * 4.0);
      } else {
         standalone_dh.set(RooArgSet(pt), 12.0, 1.5, 2.5);
      }
   }

   // Standalone RooDataHist with RooRangeBinning
   RooRealVar rvar("rvar", "range-binned variable", 2.0, 8.0);
   RooRangeBinning range_bin(2.0, 8.0, "range_only");
   rvar.setBinning(range_bin);
   RooDataHist standalone_dh_range("standalone_dh_range", "range-binned hist", RooArgSet(rvar));
   rvar.setVal(5.0);
   standalone_dh_range.add(RooArgSet(rvar), 7.5, 2.25);

   // Standalone RooDataSet (vector store, weighted with errors)
   RooDataSet standalone_ds_vec(ds_vec_wgt, "standalone_ds_vec");

   // Standalone RooDataSet (tree store, weighted with errors)
   RooAbsData::setDefaultStorageType(RooAbsData::Tree);
   RooDataSet standalone_ds_tree("standalone_ds_tree", "standalone tree dataset", RooArgSet(mass, channel, evt_w),
                                 WeightVar("evt_w"), StoreError(RooArgSet(evt_w)), StoreAsymError(RooArgSet(evt_w)));
   for (int i = 0; i < 5; ++i) {
      mass.setVal(105.0 + 10.0 * i);
      channel.setIndex(i % 2);
      standalone_ds_tree.add(RooArgSet(mass, channel), 1.0 + 0.5 * i, 0.2 * (i + 1));
   }
   RooAbsData::setDefaultStorageType(RooAbsData::Vector);

   // Standalone RooHistPdf (intOrder = 2, cdfBoundaries = true, unitNorm = false)
   RooHistPdf standalone_histpdf("standalone_histpdf", "standalone hist pdf", RooArgSet(mass), sig_template, 2);
   standalone_histpdf.setUnitNorm(false);
   standalone_histpdf.setCdfBoundaries(true);

   // Standalone RooFormulaVar
   RooFormulaVar standalone_formula("standalone_formula", "standalone formula", "@0*@1+@2", RooArgList(r, lumi, jes));

   // Standalone ModelConfig
   RooStats::ModelConfig standalone_mc(mc);
   standalone_mc.SetName("standalone_mc");

   TFile out(file, "RECREATE");
   w.Write();
   w_alt.Write();
   standalone_dh.Write("standalone_dh");
   standalone_dh_range.Write("standalone_dh_range");
   standalone_ds_vec.Write("standalone_ds_vec");
   standalone_ds_tree.Write("standalone_ds_tree");
   standalone_histpdf.Write("standalone_histpdf");
   standalone_formula.Write("standalone_formula");
   standalone_mc.Write("standalone_mc");
   standalone_htr.Write("standalone_htr");
   standalone_htr_alt.Write("standalone_htr_alt");
   htir_asym->Write("standalone_htir_asym");
   htir_toy.Write("standalone_htir_toy");
   out.Close();

   // =========================================================================
   // 5. Re-open the written file and dump ground-truth values as ROOT reads them
   // =========================================================================
   TFile in(file, "READ");
   auto *rw = static_cast<RooWorkspace *>(in.Get("w"));
   auto *r_dh = static_cast<RooDataHist *>(in.Get("standalone_dh"));
   auto *r_dh_range = static_cast<RooDataHist *>(in.Get("standalone_dh_range"));
   auto *r_ds_vec = static_cast<RooDataSet *>(in.Get("standalone_ds_vec"));
   auto *r_ds_tree = static_cast<RooDataSet *>(in.Get("standalone_ds_tree"));
   auto *r_hpdf = static_cast<RooHistPdf *>(in.Get("standalone_histpdf"));
   auto *r_fvar = static_cast<RooFormulaVar *>(in.Get("standalone_formula"));
   auto *r_htr = static_cast<RooStats::HypoTestResult *>(in.Get("standalone_htr"));
   auto *r_htr_alt = static_cast<RooStats::HypoTestResult *>(in.Get("standalone_htr_alt"));
   auto *r_htir_asym = static_cast<RooStats::HypoTestInverterResult *>(in.Get("standalone_htir_asym"));
   auto *r_htir_toy = static_cast<RooStats::HypoTestInverterResult *>(in.Get("standalone_htir_toy"));

   FILE *v = fopen(values, "w");
   dump_data_hist(v, "w.data_obs", *static_cast<RooDataHist *>(rw->data("data_obs")));
   dump_data_hist(v, "w.asimov", *static_cast<RooDataHist *>(rw->data("asimov")));
   dump_data_hist(v, "w.data_unw", *static_cast<RooDataHist *>(rw->data("data_unw")));
   dump_data_set(v, "w.ds_vec_unw", *static_cast<RooDataSet *>(rw->data("ds_vec_unw")));
   dump_data_set(v, "w.ds_vec_wgt", *static_cast<RooDataSet *>(rw->data("ds_vec_wgt")));
   dump_data_set(v, "w.ds_tree_unw", *static_cast<RooDataSet *>(rw->data("ds_tree_unw")));
   dump_data_set(v, "w.ds_tree_wgt", *static_cast<RooDataSet *>(rw->data("ds_tree_wgt")));

   dump_data_hist(v, "standalone_dh", *r_dh);
   dump_data_hist(v, "standalone_dh_range", *r_dh_range);
   dump_data_set(v, "standalone_ds_vec", *r_ds_vec);
   dump_data_set(v, "standalone_ds_tree", *r_ds_tree);

   put_s(v, "standalone_formula.expr", r_fvar->expression());
   put_s(v, "w.sig_yield.expr", static_cast<RooFormulaVar *>(rw->function("sig_yield"))->expression());
   put_s(v, "w.bkg_yield.expr", static_cast<RooFormulaVar *>(rw->function("bkg_yield"))->expression());

   put_i(v, "standalone_histpdf.intOrder", r_hpdf->getInterpolationOrder());
   put_i(v, "standalone_histpdf.unitNorm", r_hpdf->haveUnitNorm() ? 1 : 0);
   put_i(v, "standalone_histpdf.cdfBoundaries", r_hpdf->getCdfBoundaries() ? 1 : 0);
   put_d(v, "standalone_histpdf.dhSumEntries", r_hpdf->dataHist().sumEntries());

   dump_htr(v, "standalone_htr", *r_htr);
   dump_htr(v, "standalone_htr_alt", *r_htr_alt);
   dump_htir(v, "standalone_htir_asym", *r_htir_asym);
   dump_htir(v, "standalone_htir_toy", *r_htir_toy);

   fclose(v);
   in.Close();
}
