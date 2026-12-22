import { useId } from "react";
import { errorMessage } from "../../api/client.ts";
import type { OrderSummary } from "../../api/types.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import type { PollResult } from "../../hooks/usePolling.ts";
import { formatMoney } from "../../lib/format.ts";
import { formatDate } from "../../lib/time.ts";

interface OrdersPanelProps {
  orders: PollResult<OrderSummary[]>;
}

/** The signed-in customer's orders as the store holds them, so the person trying the demo
 * can check what the agent says against the truth. */
export function OrdersPanel({ orders }: OrdersPanelProps) {
  const headingId = useId();
  const list = orders.data;
  return (
    <aside className="panel orders-panel" aria-labelledby={headingId}>
      <h2 id={headingId} className="panel-heading">
        Orders
      </h2>
      {orders.loading && <Loading>Loading orders…</Loading>}
      {orders.error !== null && (
        <ErrorMessage message={`Orders could not be loaded. ${errorMessage(orders.error)}`} onRetry={orders.refresh} />
      )}
      {list !== undefined && list.length === 0 && <Empty>No orders for this customer.</Empty>}
      {list !== undefined && list.length > 0 && (
        <ul className="order-list">
          {list.map((order) => (
            <OrderItem key={order.id} order={order} />
          ))}
        </ul>
      )}
    </aside>
  );
}

function OrderItem({ order }: { order: OrderSummary }) {
  return (
    <li className="order">
      <p className="order-head">
        <span className="order-id">Order {order.id}</span>{" "}
        <span className={`badge order-${order.status}`}>{order.status}</span>
      </p>
      <dl className="facts">
        <dt>Placed</dt>
        <dd>{formatDate(order.placed_at)}</dd>
        {order.shipped_at !== null && (
          <>
            <dt>Shipped</dt>
            <dd>{formatDate(order.shipped_at)}</dd>
          </>
        )}
        {order.delivered_at !== null && (
          <>
            <dt>Delivered</dt>
            <dd>{formatDate(order.delivered_at)}</dd>
          </>
        )}
        <dt>Total</dt>
        <dd>{formatMoney(order.total_cents)}</dd>
        {order.refunded_cents > 0 && (
          <>
            <dt>Refunded</dt>
            <dd>{formatMoney(order.refunded_cents)}</dd>
          </>
        )}
      </dl>
    </li>
  );
}
