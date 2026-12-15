import { ViewHeading } from "../../components/ViewHeading.tsx";

interface ChatViewProps {
  focusHeading: boolean;
}

export function ChatView({ focusHeading }: ChatViewProps) {
  return (
    <section className="view" aria-labelledby="view-heading">
      <ViewHeading focusOnMount={focusHeading}>Chat</ViewHeading>
      <p>Chat with the support agent as the selected customer.</p>
    </section>
  );
}
