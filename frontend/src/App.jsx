import { useState } from "react";
import { Loader2, Sparkles, Workflow } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Textarea } from "@/components/ui/textarea";
import { Alert, AlertTitle, AlertDescription } from "@/components/ui/alert";
import {
  Accordion,
  AccordionItem,
  AccordionTrigger,
  AccordionContent,
} from "@/components/ui/accordion";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import "./App.css";

// Real example notes spanning all three urgency levels, for the sidebar's quick-start buttons.
// These only pre-fill the textarea - they never auto-submit, so trying one costs nothing until
// the user deliberately clicks "Assess patient".
const EXAMPLE_NOTES = [
  {
    label: "Chest pain",
    hint: "Urgent",
    text: "72yo male, sudden crushing chest pain radiating down left arm, sweating profusely, started 20 minutes ago.",
  },
  {
    label: "Abdominal pain",
    hint: "Medium",
    text: "45yo female with abdominal pain and low-grade fever for the past 2 days, no vomiting.",
  },
  {
    label: "Sore throat",
    hint: "Non-Urgent",
    text: "30yo male with mild sore throat and slight cough for 3 days, no fever, otherwise feeling well.",
  },
];

// Mirrors the graph in src/agents_workflow.py - kept as short labels, not the full node names.
const PIPELINE_STEPS = [
  "Extract symptoms, anatomy, and onset from the note",
  "Retrieve matching passages from the Merck Manual",
  "Classify urgency using the note and retrieved passages",
  "Safety audit - may loop back to reclassify if rejected",
  "Deterministic red-flag check enforces a safety floor",
];

// Maps a canonical TriageLevel string (see src/triage_levels.py in the backend) to the Badge
// variant that represents its urgency. One lookup table here means a new level only ever needs
// one new line, instead of a scattered if/else chain.
const LEVEL_BADGE_VARIANT = {
  "Urgent (High Risk)": "destructive",
  "Medium Urgency (Medium Risk)": "warning",
  "Non-Urgent (Low Risk)": "success",
};

function TriageForm() {
  const [result, setResult] = useState(null); // null = "nothing submitted yet"
  const [notes, setNotes] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  async function handleSubmit() {
    setIsLoading(true);
    try {
      const response = await fetch("http://localhost:8000/api/v1/triage", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ raw_clinical_notes: notes }),
      });
      if (!response.ok) {
        const errorBody = await response.json();
        throw new Error(errorBody.detail || "Request failed");
      }
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error("Fetch failed:", error);
      setResult({ error: error.message });
    } finally {
      // Runs whether the try succeeded or the catch fired - the one place guaranteed to
      // turn the loading state back off no matter what happened.
      setIsLoading(false);
    }
  }

  // Free, instant, no API call - for iterating on layout/styling without spending anything.
  function loadMockResult() {
    setResult({
      assigned_triage_level: "Urgent (High Risk)",
      clinical_justification:
        "Sudden-onset crushing substernal chest pain with radiation to the left arm, consistent with acute coronary syndrome.",
      triggered_red_flags: ["Acute Coronary Syndrome"],
      red_flag_override: true,
      audit_unresolved: false,
      critic_feedback: null,
      reference_match_found: true,
      similarity_threshold: 0.7,
      retrieved_passages: [
        {
          condition: "Acute Coronary Syndrome",
          acuity: "Urgent",
          typical_onset: "sudden, minutes to hours",
          red_flags: ["crushing chest pain", "radiation to the arm", "diaphoresis"],
          key_treatment: "Aspirin, ECG within 10 minutes, troponin, reperfusion if ST-elevation",
          similarity: 0.83,
        },
        {
          condition: "Unstable Angina",
          acuity: "Urgent",
          typical_onset: "sudden, minutes to hours",
          red_flags: ["chest pain at rest", "new onset with exertion"],
          key_treatment: "Continuous monitoring, serial troponins, cardiology consult",
          similarity: 0.76,
        },
      ],
    });
  }

  return (
    <div className="mx-auto grid w-full max-w-5xl grid-cols-1 gap-6 px-4 py-10 lg:grid-cols-[1fr_320px] lg:items-start">
      <div className="flex w-full flex-col gap-6">
        <div>
          <h1 className="text-2xl font-semibold text-foreground">Triage Copilot</h1>
          <p className="text-sm text-muted-foreground">
            Describe the patient presentation below to get an urgency assessment.
          </p>
          {/* Persistent, not an Alert - this must always be visible, not styled as an alarm
              (that would dilute what Alert means everywhere else on this page). Not a medical
              device; see the project README for the full disclaimer. */}
          <p className="mt-2 text-xs text-muted-foreground">
            Decision-support only, not a medical device. Always apply independent clinical
            judgment - do not act on this output alone.
          </p>
        </div>

        <Textarea
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="e.g. 72yo female, sudden crushing chest pain radiating down left arm, started 30 minutes ago"
          rows={5}
          disabled={isLoading}
        />

        <div className="flex items-center gap-3">
          <Button onClick={handleSubmit} disabled={isLoading}>
            {isLoading && <Loader2 className="animate-spin" />}
            {isLoading ? "Analyzing..." : "Assess patient"}
          </Button>
          <Button onClick={loadMockResult} variant="ghost" size="sm" disabled={isLoading}>
            Load mock result (no API call)
          </Button>
        </div>

        {result && !result.error && (
          <Card className="animate-in fade-in slide-in-from-bottom-2 duration-300">
            <CardHeader>
              <div className="flex items-center gap-2">
                <CardTitle>Assessment</CardTitle>
                <Badge variant={LEVEL_BADGE_VARIANT[result.assigned_triage_level] ?? "secondary"}>
                  {result.assigned_triage_level}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              <p className="text-sm text-foreground">{result.clinical_justification}</p>

              {result.red_flag_override && (
                <Alert variant="destructive">
                  <AlertTitle>Deterministic safety override</AlertTitle>
                  <AlertDescription>
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {result.triggered_red_flags.map((flag) => (
                        <Badge key={flag} variant="destructive">
                          {flag}
                        </Badge>
                      ))}
                    </div>
                  </AlertDescription>
                </Alert>
              )}

              {!result.red_flag_override && result.triggered_red_flags?.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {result.triggered_red_flags.map((flag) => (
                    <Badge key={flag} variant="outline">
                      {flag}
                    </Badge>
                  ))}
                </div>
              )}

              {result.audit_unresolved && (
                <Alert variant="warning">
                  <AlertTitle>Unresolved audit</AlertTitle>
                  <AlertDescription>
                    The safety auditor never agreed with this level after multiple revisions.
                    {result.critic_feedback && (
                      <p className="mt-1 italic">"{result.critic_feedback}"</p>
                    )}
                  </AlertDescription>
                </Alert>
              )}

              {!result.reference_match_found && (
                <Alert>
                  <AlertTitle>No reference match</AlertTitle>
                  <AlertDescription>
                    No passage in the knowledge base reached the similarity threshold. This
                    assessment rests on general clinical knowledge, not retrieved literature.
                  </AlertDescription>
                </Alert>
              )}

              {result.retrieved_passages?.length > 0 && (
                <Accordion>
                  {result.retrieved_passages.map((passage, index) => (
                    <AccordionItem key={index} value={String(index)}>
                      <AccordionTrigger>
                        Condition: {passage.condition} · similarity {passage.similarity.toFixed(2)}
                      </AccordionTrigger>
                      <AccordionContent className="flex flex-col gap-1.5">
                        <p>
                          <span className="font-semibold text-foreground">Acuity:</span>{" "}
                          {passage.acuity}
                        </p>
                        <p>
                          <span className="font-semibold text-foreground">Typical onset:</span>{" "}
                          {passage.typical_onset}
                        </p>
                        <p>
                          {/* "for this condition" disambiguates from the case's own
                              triggered_red_flags above - these describe the reference card,
                              not flags actually detected in the submitted note. */}
                          <span className="font-semibold text-foreground">
                            Red flags for this condition:
                          </span>{" "}
                          {passage.red_flags?.length > 0
                            ? passage.red_flags.join(", ")
                            : "None noted"}
                        </p>
                        <p>
                          <span className="font-semibold text-foreground">Key treatment:</span>{" "}
                          {passage.key_treatment}
                        </p>
                      </AccordionContent>
                    </AccordionItem>
                  ))}
                </Accordion>
              )}
            </CardContent>
          </Card>
        )}

        {result?.error && (
          <Alert
            variant="destructive"
            className="animate-in fade-in slide-in-from-bottom-2 duration-300"
          >
            <AlertTitle>Request failed</AlertTitle>
            <AlertDescription>{result.error}</AlertDescription>
          </Alert>
        )}
      </div>

      <div className="flex w-full flex-col gap-6">
        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Sparkles className="size-4 text-muted-foreground" />
              <CardTitle className="text-sm">Try an example</CardTitle>
            </div>
          </CardHeader>
          <CardContent className="flex flex-col gap-2">
            {EXAMPLE_NOTES.map((example) => (
              <Button
                key={example.label}
                variant="outline"
                size="sm"
                className="h-auto justify-start whitespace-normal text-left"
                disabled={isLoading}
                onClick={() => setNotes(example.text)}
              >
                <span className="flex flex-col items-start gap-0.5">
                  <span className="font-medium">{example.label}</span>
                  <span className="text-xs text-muted-foreground">{example.hint}</span>
                </span>
              </Button>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div className="flex items-center gap-2">
              <Workflow className="size-4 text-muted-foreground" />
              <CardTitle className="text-sm">How this works</CardTitle>
            </div>
          </CardHeader>
          <CardContent>
            <ol className="flex flex-col gap-2 text-sm text-muted-foreground">
              {PIPELINE_STEPS.map((step, index) => (
                <li key={step} className="flex gap-2">
                  <span className="font-medium text-foreground">{index + 1}.</span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

export default function App() {
  return <TriageForm />;
}
