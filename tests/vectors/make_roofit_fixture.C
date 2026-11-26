// Writes a small synthetic RooFit file and the values ROOT itself gives for its objects:
//
//     root -l -b -q 'make_roofit_fixture.C("roofit-6.38.root", "roofit-6.38_values.txt")'
//
// The file holds a workspace `w` (variables of every kind of range and error, a category with states out of order,
// a sum and a product of pdfs, a RooDataSet in a vector store, a RooDataSet in a tree store, a RooDataHist, an
// embedded RooDataHist, a snapshot, two named sets, a generic object, and for sumEntries a weighted RooDataSet in
// a vector store and one in a tree store and a RooDataHist of x and the category), the fit result `fit` of the product pdf
// to the dataset (MINOS on `mean`), and the fit's final parameters as a RooArgSet `params` and a RooArgList
// `plist`. The values file has one line per value, `name value`, numbers with 17 significant digits.

#include "RooAddPdf.h"
#include "RooArgList.h"
#include "RooArgSet.h"
#include "RooCategory.h"
#include "RooDataHist.h"
#include "RooDataSet.h"
#include "RooExponential.h"
#include "RooFitResult.h"
#include "RooGaussian.h"
#include "RooProdPdf.h"
#include "RooRandom.h"
#include "RooRealVar.h"
#include "RooWorkspace.h"
#include "TFile.h"
#include "TMatrixDSym.h"
#include "TNamed.h"

#include <cstdio>

static void put(FILE *out, const char *name, double v) { fprintf(out, "%s %.17g\n", name, v); }

static void put_var(FILE *out, const char *prefix, const RooRealVar &v)
{
   fprintf(out, "%s.%s.title %s\n", prefix, v.GetName(), v.GetTitle());
   for (auto [what, value] : {std::pair<const char *, double>{"value", v.getVal()}, {"error", v.getError()},
                              {"error_low", v.getAsymErrorLo()}, {"error_high", v.getAsymErrorHi()},
                              {"min", v.getMin()}, {"max", v.getMax()}}) {
      fprintf(out, "%s.%s.%s %.17g\n", prefix, v.GetName(), what, value);
   }
   fprintf(out, "%s.%s.flags %d %d %d\n", prefix, v.GetName(), v.hasError(), v.hasAsymError(), v.isConstant());
}

static void put_set(FILE *out, const char *prefix, const RooAbsCollection &set)
{
   for (auto *a : set) {
      if (auto *v = dynamic_cast<RooRealVar *>(a)) put_var(out, prefix, *v);
   }
}

void make_roofit_fixture(const char *file = "roofit.root", const char *values = "roofit_values.txt")
{
   using namespace RooFit;
   RooRandom::randomGenerator()->SetSeed(4357);
   RooWorkspace w("w", "synthetic workspace");

   RooRealVar x("x", "observable x", 0, 10);
   x.setBins(20);
   RooRealVar y("y", "observable y", -5, 5);
   RooRealVar mean("mean", "Gaussian mean", 5, 0, 10);
   RooRealVar sigma("sigma", "Gaussian width", 1.2, 0.1, 5);
   RooRealVar tau("tau", "slope", -0.3, -2, 0.0);
   RooRealVar nsig("nsig", "signal yield", 60, 0, 1000);
   RooRealVar nbkg("nbkg", "background yield", 190, 0, 1000);
   RooRealVar ymean("ymean", "y mean", 0, -1, 1);
   RooRealVar ywidth("ywidth", "y width", 1.5, "");  // a constant: no range
   RooRealVar unbounded("unbounded", "no range", 2.5, -RooNumber::infinity(), RooNumber::infinity());
   unbounded.setError(0.25);
   unbounded.setAsymError(-0.125, 0.5);
   RooGaussian sig("sig", "signal", x, mean, sigma);
   RooExponential bkg("bkg", "background", x, tau);
   RooAddPdf model("model", "signal plus background", RooArgList(sig, bkg), RooArgList(nsig, nbkg));
   RooGaussian gy("gy", "y pdf", y, ymean, ywidth);
   RooProdPdf prod("prod", "model times y pdf", RooArgList(model, gy));
   RooCategory cat("cat", "channel");
   cat.defineType("C", 7);
   cat.defineType("A", 3);
   cat.defineType("B", -1);
   cat.setLabel("A");

   w.import(prod);
   w.import(cat);
   w.import(unbounded);

   std::unique_ptr<RooDataSet> data{prod.generate(RooArgSet(x, y), 250)};
   data->SetName("data");
   data->SetTitle("generated x and y");
   RooDataHist hist("hist", "x binned", RooArgSet(x), *data);
   RooDataHist embedded("embedded", "x binned, embedded", RooArgSet(x), *data);
   RooAbsData::setDefaultStorageType(RooAbsData::Tree);
   RooDataSet tree_data("tdata", "x and cat in a tree", RooArgSet(x, cat));
   for (int i = 0; i < 5; i++) {
      x.setVal(1.5 * i + 0.25);
      cat.setIndex(i % 2 ? 3 : 7);
      tree_data.add(RooArgSet(x, cat));
   }
   RooAbsData::setDefaultStorageType(RooAbsData::Vector);
   w.import(*data);
   w.import(hist);
   w.import(tree_data);
   w.import(embedded, Embedded());

   RooFitResult *fit = w.pdf("prod")->fitTo(*w.data("data"), Save(), Minos(RooArgSet(*w.var("mean"))), PrintLevel(-1),
                                             Verbose(false));
   fit->SetName("fit");
   w.saveSnapshot("fitted", RooArgSet(*w.var("mean"), *w.var("sigma"), *w.var("tau")));
   w.defineSet("observables", "x,y");
   w.defineSet("yields", "nsig,nbkg");
   TNamed note("note", "a generic object");
   w.import(note);

   // Datasets for sumEntries(): weighted in a vector store and in a tree store, and binned in x and the category.
   RooRealVar weight("weight", "event weight", 0, 10);
   RooDataSet weighted("wdata", "weighted x", RooArgSet(x, weight), WeightVar("weight"));
   RooAbsData::setDefaultStorageType(RooAbsData::Tree);
   RooDataSet tree_weighted("twdata", "weighted x in a tree", RooArgSet(x, weight), WeightVar("weight"));
   RooAbsData::setDefaultStorageType(RooAbsData::Vector);
   for (int i = 0; i < 7; i++) {
      x.setVal(1.25 * i + 0.5);
      weighted.add(RooArgSet(x), 0.1 * (i + 1));
      tree_weighted.add(RooArgSet(x), 0.1 * (i + 1));
   }
   RooDataHist hist2("hist2", "x and cat binned", RooArgSet(x, cat), tree_data);
   w.import(weighted);
   w.import(tree_weighted);
   w.import(hist2);

   TFile out(file, "RECREATE");
   w.Write();
   fit->Write("fit");
   RooArgSet params(fit->floatParsFinal());
   params.Write("params");
   RooArgList plist(fit->floatParsFinal());
   plist.Write("plist");
   out.Close();

   FILE *v = fopen(values, "w");
   fprintf(v, "fit.status %d\nfit.covQual %d\nfit.numInvalidNLL %d\n", fit->status(), fit->covQual(), fit->numInvalidNLL());
   put(v, "fit.minNll", fit->minNll());
   put(v, "fit.edm", fit->edm());
   for (unsigned i = 0; i < fit->numStatusHistory(); i++) {
      fprintf(v, "fit.history %s %d\n", fit->statusLabelHistory(i), fit->statusCodeHistory(i));
   }
   put_set(v, "fit.const", fit->constPars());
   put_set(v, "fit.init", fit->floatParsInit());
   put_set(v, "fit.final", fit->floatParsFinal());
   const auto &pars = fit->floatParsFinal();
   for (int i = 0; i < pars.getSize(); i++) {
      for (int j = 0; j < pars.getSize(); j++) {
         fprintf(v, "fit.correlation %s %s %.17g\n", pars[i].GetName(), pars[j].GetName(),
                 fit->correlation(pars[i].GetName(), pars[j].GetName()));
         fprintf(v, "fit.covariance %d %d %.17g\n", i, j, fit->covarianceMatrix()(i, j));
      }
      fprintf(v, "fit.global %s %.17g\n", pars[i].GetName(), fit->globalCorr(pars[i].GetName()));
   }
   put_set(v, "w", w.allVars());
   put_set(v, "fitted", *w.getSnapshot("fitted"));
   for (auto *d : w.allData()) fprintf(v, "w.data %s %s %d %.17g\n", d->ClassName(), d->GetName(), d->numEntries(), d->sumEntries());
   for (auto *d : w.allEmbeddedData()) {
      fprintf(v, "w.embedded %s %s %d %.17g\n", d->ClassName(), d->GetName(), d->numEntries(), d->sumEntries());
   }
   fclose(v);
}
