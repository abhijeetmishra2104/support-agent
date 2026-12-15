import { ViewHeading } from "../../components/ViewHeading.tsx";

interface MemoryViewProps {
  focusHeading: boolean;
}

export function MemoryView({ focusHeading }: MemoryViewProps) {
  return (
    <section className="view" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Memory</ViewHeading>
      <p>What the agent remembers about the selected customer.</p>
    </section>
  );
}
