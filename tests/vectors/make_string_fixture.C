// Rebuild with ROOT 6 in a scratch working directory:
//   root -l -b -q /path/to/hep-root/tests/vectors/make_string_fixture.C
// Copy scalar_strings.root beside this macro. ROOT 6.38 generated the committed fixture.
#include <string>
#include <vector>
#include "TFile.h"
#include "TString.h"
#include "TTree.h"
void make_string_fixture() {
  TFile output("scalar_strings.root", "RECREATE");
  TTree tree("MetaData", "Detector-independent scalar string fixture");
  std::string text;
  TString title;
  std::vector<std::string> tags;
  tree.Branch("text", &text);
  tree.Branch("title", &title);
  tree.Branch("tags", &tags);
  const std::vector<std::string> values = {"", "metadata", "μ-metadata", std::string(300, 'x'), std::string("a\0b", 3)};
  for (const auto &value : values) {
    text = value;
    title = TString(value.data(), value.size());
    tags = {value};
    tree.Fill();
  }
  tree.Write();
}
