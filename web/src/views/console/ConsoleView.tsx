import { ViewHeading } from "../../components/ViewHeading.tsx";

interface ConsoleViewProps {
  focusHeading: boolean;
}

export function ConsoleView({ focusHeading }: ConsoleViewProps) {
  return (
    <section className="view" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Console</ViewHeading>
      <p>Escalated tickets waiting for a person.</p>
    </section>
  );
}
